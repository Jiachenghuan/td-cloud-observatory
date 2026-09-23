"""Detection-supervised tuning of the last two DINOv3 blocks on cached frozen prefixes."""
import argparse
import math
import time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from transformers import AutoModel
from .common import ROOT,ART,manifest,read_json,save_json,seed_all
from .features import local_model_hashes
from .dense_center import CenterHead,targets_heatmap,focal_heatmap,decode
from .proposals import evaluate


def extract(split):
    m=manifest();ss=[s for s in m['samples'] if s['split']==split]
    out=ART/'dense_prefix';out.mkdir(parents=True,exist_ok=True)
    signature=dict(read_json(ART/'dense_center/train.json')['signature'],prefix_layers=10,quantization='float16')
    meta=out/f'{split}.json'
    if meta.exists():
        assert read_json(meta)['signature']==signature;return
    assert local_model_hashes(signature['model'])==signature['model_hashes']
    model=AutoModel.from_pretrained(signature['model'],local_files_only=True).cuda().eval().requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    arr=np.lib.format.open_memmap(out/f'{split}.npy',mode='w+',dtype=np.float16,shape=(len(ss),3,1605,768))
    start=time.time()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,s in enumerate(ss):
            a=np.load(ROOT/s['sequence'],mmap_mode='r',allow_pickle=False)
            x=torch.from_numpy(a[[0,3,6]].copy()).cuda()[:,None].expand(-1,3,-1,-1)
            x=(x-mean)/std
            h=model.embeddings(x);rope=model.rope_embeddings(x)
            for layer in model.layer[:10]:h=layer(h,position_embeddings=rope)
            arr[i]=h.half().cpu().numpy()
            if (i+1)%100==0:print('prefix',split,i+1,round(time.time()-start,1),flush=True)
    arr.flush();save_json(meta,dict(signature=signature,samples=[s['id'] for s in ss],seconds=time.time()-start))


class RefineModel(nn.Module):
    def __init__(self,initial):
        super().__init__()
        self.backbone=AutoModel.from_pretrained(initial['signature']['model'],local_files_only=True)
        self.backbone.requires_grad_(False)
        for layer in self.backbone.layer[-2:]:layer.requires_grad_(True)
        self.backbone.norm.requires_grad_(True)
        self.head=CenterHead();self.head.load_state_dict(initial['model'])

    def forward(self,prefix):
        b=prefix.shape[0];h=prefix.float().flatten(0,1)
        # Frozen-prefix cache and deployment both use the evaluation RoPE grid.
        self.backbone.rope_embeddings.eval()
        rope=self.backbone.rope_embeddings(torch.empty(1,3,640,640,device=h.device))
        for layer in self.backbone.layer[-2:]:h=layer(h,position_embeddings=rope)
        f=self.backbone.norm(h)[:,5:].float().permute(0,2,1).reshape(b,3,768,40,40)
        features=torch.cat([f[:,0],f[:,0]-f[:,1:].mean(1)],1).half()
        return self.head(features)


def train(args):
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists():raise FileExistsError(out)
    m=manifest();ss={s['id']:s for s in m['samples']};gt=defaultdict(list)
    for t in m['targets']:gt[t['sample_id']].append(t)
    arrays={s:np.load(ART/f'dense_prefix/{s}.npy',mmap_mode='r') for s in ['train','val']}
    metas={s:read_json(ART/f'dense_prefix/{s}.json') for s in arrays}
    assert metas['train']['signature']==metas['val']['signature']
    initial=torch.load(ROOT/'runs/dense_center/best.pt',map_location='cpu',weights_only=False)
    labels=torch.stack([targets_heatmap([t['box'] for t in gt[sid]]) for sid in metas['train']['samples']]).cuda()
    model=RefineModel(initial).cuda();backbone_params=[p for p in model.backbone.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([dict(params=backbone_params,lr=5e-6),dict(params=model.head.parameters(),lr=5e-5)],weight_decay=.05)
    params=[p for p in model.parameters() if p.requires_grad]
    n=len(arrays['train']);steps=math.ceil(n/(args.batch*args.accumulation))
    def factor(step):
        if step<steps:return (step+1)/steps
        return .1+.9*(1+math.cos(math.pi*(step-steps)/max(1,(args.epochs-1)*steps)))/2
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    save_json(out/'config.json',dict(args=vars(args),backbone_lr=5e-6,head_lr=5e-5,
        trainable_backbone=sum(p.numel() for p in backbone_params),trainable_head=sum(p.numel() for p in model.head.parameters()),
        initial_head='runs/dense_center/best.pt',test_used_for_selection=False,
        protocol='Select checkpoint by validation Recall@5, IoU>=0.5. Test already evaluated for earlier recipe, not pristine.'))
    best=(-1.,-1.);best_epoch=0;history=[];start=time.time();torch.cuda.reset_peak_memory_stats()
    probe=backbone_params[0].detach().clone()
    for epoch in range(1,args.epochs+1):
        model.train();order=np.random.permutation(n);total=0.;optimizer.zero_grad(set_to_none=True)
        for j,i in enumerate(range(0,n,args.batch)):
            ids=order[i:i+args.batch];x=torch.from_numpy(np.array(arrays['train'][ids],copy=True)).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
            loss=focal_heatmap(logits.float(),labels[ids])
            group_start=(j//args.accumulation)*args.accumulation*args.batch
            group_n=min(args.accumulation*args.batch,n-group_start)
            (loss*len(ids)/group_n).backward();total+=float(loss.detach())*len(ids)
            if (j+1)%args.accumulation==0 or i+args.batch>=n:
                nn.utils.clip_grad_norm_(params,1.);optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            if (j+1)%100==0:print('epoch',epoch,'images',i+len(ids),'loss',total/(i+len(ids)),flush=True)
        model.eval();pred={}
        with torch.inference_mode():
            for i in range(0,len(arrays['val']),args.batch):
                x=torch.from_numpy(np.array(arrays['val'][i:i+args.batch],copy=True)).cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
                for sid,pp in zip(metas['val']['samples'][i:i+args.batch],decode(logits.float(),initial['box_size'])):pred[sid]=pp
        metric=evaluate(pred,[ss[sid] for sid in metas['val']['samples']],[t for t in m['targets'] if t['split']=='val'])
        key=(metric['recall'],metric['image_all_targets_covered'])
        row=dict(epoch=epoch,train_loss=total/n,val_recall5=key[0],seconds=time.time()-start)
        history.append(row);save_json(out/'history.json',history)
        if key>best:
            best=key;best_epoch=epoch
            delta={k:p.detach().cpu().clone() for k,p in model.backbone.named_parameters() if p.requires_grad}
            torch.save(dict(model={k:v.detach().cpu() for k,v in model.head.state_dict().items()},
                backbone_delta=delta,prefix_quantization='float16',signature=initial['signature'],box_size=initial['box_size'],
                epoch=epoch,metrics=metric,seed=args.seed),out/'best.pt')
            save_json(out/'val_predictions.json',dict(predictions=pred,metrics=metric))
        print(row,'best_epoch',best_epoch,flush=True)
        if epoch>=10 and epoch-best_epoch>=8:break
    assert all(p.grad is None for p in model.backbone.parameters() if not p.requires_grad)
    update=float((backbone_params[0].detach()-probe).abs().max());assert update>0
    save_json(out/'resources.json',dict(seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        best_epoch=best_epoch,epochs=len(history),best_val_recall=best[0],backbone_probe_max_update=update))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--extract',choices=['train','val'])
    ap.add_argument('--epochs',type=int,default=25);ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--accumulation',type=int,default=4);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--output',default='runs/dense_center_refine')
    args=ap.parse_args();seed_all(args.seed)
    if args.extract:extract(args.extract)
    else:train(args)


if __name__=='__main__':main()

"""DINOv3 dense temporal features + supervised center heatmap, image-only Recall@5."""
import argparse
import math
import time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from .common import ROOT, ART, manifest, save_json, read_json, seed_all
from .features import local_model_hashes
from .proposals import evaluate


class CenterHead(nn.Module):
    def __init__(self,num_classes=1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1536,128,1),nn.GroupNorm(16,128),nn.GELU(),nn.Dropout2d(.15),
            nn.Conv2d(128,128,3,padding=1),nn.GroupNorm(16,128),nn.GELU(),
            nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),
            nn.Conv2d(128,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),
            nn.Conv2d(64,32,3,padding=1),nn.GroupNorm(8,32),nn.GELU(),nn.Conv2d(32,num_classes,1))
        nn.init.constant_(self.net[-1].bias,-2.19)
    def forward(self,x):return self.net(x.float())[:,0]


def targets_heatmap(boxes,size=160,sigma=2.):
    y,x=np.mgrid[:size,:size];h=np.zeros((size,size),np.float32)
    for b in boxes:
        cx=(b[0]+b[2])/8-.5;cy=(b[1]+b[3])/8-.5
        ix=int(np.clip(round(cx),0,size-1));iy=int(np.clip(round(cy),0,size-1))
        g=np.exp(-((x-ix)**2+(y-iy)**2)/(2*sigma**2))
        h=np.maximum(h,g.astype(np.float32))
    return torch.from_numpy(h)


def focal_heatmap(logits,target):
    p=logits.sigmoid().clamp(1e-5,1-1e-5);pos=target.eq(1);neg=~pos
    loss=-(p.log()*(1-p)**2*pos+(1-p).log()*p**2*(1-target)**4*neg)
    return loss.sum()/pos.sum().clamp_min(1)


def decode(heatmaps,box_size,k=5):
    # Spatial peak suppression, fixed physical box extent learned from training labels.
    h=heatmaps.sigmoid();peaks=h*F.max_pool2d(h[:,None],9,1,4).squeeze(1).eq(h)
    vals,ids=peaks.flatten(1).topk(k,dim=1);output=[]
    for scores,indices in zip(vals.cpu().tolist(),ids.cpu().tolist()):
        pp=[]
        for score,index in zip(scores,indices):
            if score<=0:continue
            iy,ix=divmod(index,h.shape[-1]);cx=(ix+.5)*4;cy=(iy+.5)*4;w,bh=box_size
            pp.append(dict(box=np.clip([cx-w/2,cy-bh/2,cx+w/2,cy+bh/2],0,640).tolist(),score=score))
        output.append(pp)
    return output


def extract(split):
    m=manifest();samples=[s for s in m['samples'] if s['split']==split]
    out=ART/'dense_center';out.mkdir(parents=True,exist_ok=True)
    path=out/f'{split}.npy';meta=out/f'{split}.json'
    source=read_json(ART/'dinov3/features_oracle_metadata.json')['signature']['model']
    signature=dict(manifest=m['fingerprint'],model=source,model_hashes=local_model_hashes(source),
        frames=[0,3,6],size=640,representation='current patch tokens concat (current - mean past patch tokens)',version=1)
    if meta.exists():
        assert read_json(meta)['signature']==signature;return
    model=AutoModel.from_pretrained(source,local_files_only=True,use_safetensors=True).cuda().eval().requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=(len(samples),1536,40,40))
    start=time.time();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i,s in enumerate(samples):
            a=np.load(ROOT/s['sequence'],mmap_mode='r',allow_pickle=False)
            x=torch.from_numpy(a[[0,3,6]].copy()).cuda()[:,None].expand(-1,3,-1,-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=model(pixel_values=(x-mean)/std).last_hidden_state[:,5:]
            f=y.float().permute(0,2,1).reshape(3,768,40,40)
            arr[i]=torch.cat([f[0],f[0]-f[1:].mean(0)],0).half().cpu().numpy()
            if (i+1)%50==0:print(split,i+1,len(samples),round(time.time()-start,1),flush=True)
    arr.flush()
    save_json(meta,dict(signature=signature,samples=[s['id'] for s in samples],seconds=time.time()-start,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


def train(args):
    m=manifest();out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists():raise FileExistsError(out)
    sm={s['id']:s for s in m['samples']};gt=defaultdict(list)
    for t in m['targets']:gt[t['sample_id']].append(t)
    arrays={s:np.load(ART/f'dense_center/{s}.npy',mmap_mode='r') for s in ('train','val')}
    meta={s:read_json(ART/f'dense_center/{s}.json') for s in arrays}
    assert meta['train']['signature']==meta['val']['signature']
    box_size=np.median([np.array(t['raw_box'][2:])-t['raw_box'][:2] for t in m['targets'] if t['split']=='train'],axis=0).tolist()
    labels=torch.stack([targets_heatmap([t['box'] for t in gt[sid]]) for sid in meta['train']['samples']]).cuda()
    # CPU memory mapping bounds RAM; only current minibatch is transferred to the GPU.
    model=CenterHead().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    history=[];best=(-1.,-1.);best_epoch=0;start=time.time();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,args.epochs+1):
        model.train();total=0.;order=np.random.permutation(len(arrays['train']))
        for ids in np.array_split(order,math.ceil(len(order)/args.batch)):
            x=torch.from_numpy(np.array(arrays['train'][ids],copy=True)).cuda()
            optimizer.zero_grad(set_to_none=True)
            target=labels[ids]
            if args.translate:
                dy,dx=np.random.randint(-4,5,size=2)
                x=F.pad(x,(4,4,4,4))[:,:,4+dy:44+dy,4+dx:44+dx]
                target=F.pad(target,(16,16,16,16))[:,16+4*dy:176+4*dy,16+4*dx:176+4*dx]
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
            loss=focal_heatmap(logits.float(),target);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval();pred={}
        with torch.inference_mode():
            for i in range(0,len(arrays['val']),args.batch):
                x=torch.from_numpy(np.array(arrays['val'][i:i+args.batch],copy=True)).cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
                for sid,pp in zip(meta['val']['samples'][i:i+args.batch],decode(logits.float(),box_size)):
                    pred[sid]=pp
        metrics=evaluate(pred,[sm[sid] for sid in meta['val']['samples']],[t for t in m['targets'] if t['split']=='val'])
        key=(metrics['recall'],metrics['image_all_targets_covered'])
        row=dict(epoch=epoch,train_loss=total/len(order),val_recall5=key[0],val_all_images=key[1],seconds=time.time()-start)
        history.append(row);save_json(out/'history.json',history)
        if key>best:
            best=key;best_epoch=epoch
            torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},signature=meta['train']['signature'],
                box_size=box_size,epoch=epoch,metrics=metrics,seed=args.seed,training_args=vars(args)),out/'best.pt')
            save_json(out/'val_predictions.json',dict(predictions=pred,metrics=metrics))
        print(row,'best_epoch',best_epoch,flush=True)
        if epoch>=12 and epoch-best_epoch>=args.patience:break
    save_json(out/'resources.json',dict(seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        best_epoch=best_epoch,epochs=len(history),best_val_recall=best[0]))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--extract',choices=['train','val','test']);ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--batch',type=int,default=8);ap.add_argument('--patience',type=int,default=10)
    ap.add_argument('--translate',action='store_true');ap.add_argument('--output',default='runs/dense_center')
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args();seed_all(args.seed)
    if args.extract:extract(args.extract)
    else:train(args)


if __name__=='__main__':main()

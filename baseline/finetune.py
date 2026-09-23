"""Supervised image-level DINOv3 last-block fine-tuning with a temporal head."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel
from sklearn.metrics import average_precision_score

from .common import ROOT, ART, manifest, save_json, seed_all, fingerprint
from .features import crop_sequence, local_model_hashes
from .forecast import TemporalHead, metrics, select_threshold


class SequenceCrops(Dataset):
    def __init__(self, records, samples, signature):
        self.records=records;self.samples=samples;self.signature=signature

    def __len__(self):return len(self.records)

    def __getitem__(self,index):
        r=self.records[index]
        a=np.load(ROOT/self.samples[r['sample_id']]['sequence'],mmap_mode='r',allow_pickle=False)
        x0,y0,x1,y1=r['box']
        x=crop_sequence(a,((x0+x1)/2,(y0+y1)/2),self.signature['crop_size'],self.signature['size'])
        return x,float(r['label'])


class FineTuneModel(nn.Module):
    def __init__(self,source,mean,std,last_blocks=2):
        super().__init__()
        self.backbone=AutoModel.from_pretrained(source,local_files_only=True,use_safetensors=True)
        assert self.backbone.config.model_type=='dinov3_vit'
        self.backbone.requires_grad_(False)
        assert 0<last_blocks<=len(self.backbone.layer)
        for layer in self.backbone.layer[-last_blocks:]:layer.requires_grad_(True)
        self.backbone.norm.requires_grad_(True)
        # Non-reentrant checkpointing also works when preceding frozen outputs have no gradient.
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.head=TemporalHead(self.backbone.config.hidden_size*2,'transformer',128)
        self.register_buffer('feature_mean',mean.clone())
        self.register_buffer('feature_std',std.clone())
        self.register_buffer('image_mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('image_std',torch.tensor([.229,.224,.225])[None,:,None,None])
        self.patch_start=1+self.backbone.config.num_register_tokens

    def forward(self,x):
        b,t,c,h,w=x.shape
        images=(x.reshape(b*t,c,h,w)-self.image_mean)/self.image_std
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=self.backbone(pixel_values=images).last_hidden_state
        # Keep head FP32, consistent with frozen baseline; keep the differentiable backbone graph.
        features=torch.cat([y[:,0],y[:,self.patch_start:].mean(1)],dim=-1).float().reshape(b,t,-1)
        return self.head((features-self.feature_mean)/self.feature_std)


@torch.inference_mode()
def predict(model,loader):
    model.eval();ys=[];ps=[];total=0.
    for x,y in loader:
        y=y.float().cuda();logits=model(x.cuda(non_blocking=True))
        total+=float(nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='sum'))
        ys.extend(y.cpu().tolist());ps.extend(logits.sigmoid().cpu().tolist())
    return np.array(ys),np.array(ps),total/max(len(ys),1)


def trainable_snapshot(model):
    return {k:p.detach().cpu().clone() for k,p in model.named_parameters() if p.requires_grad}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--patience',type=int,default=8)
    ap.add_argument('--min-epochs',type=int,default=12)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--accumulation',type=int,default=8)
    ap.add_argument('--last-blocks',type=int,default=2)
    ap.add_argument('--backbone-lr',type=float,default=5e-6)
    ap.add_argument('--head-lr',type=float,default=1e-4)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--output',default='runs/finetune_dinov3/transformer_seed42')
    ap.add_argument('--smoke-only',action='store_true')
    args=ap.parse_args();seed_all(args.seed)
    out=ROOT/args.output
    if (out/'training_best.pt').exists() and not args.smoke_only:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    cache=torch.load(ART/'dinov3/features_oracle.pt',map_location='cpu',weights_only=False)
    signature=cache['signature'];m=manifest()
    assert m['fingerprint']==signature['manifest']
    source=signature['model'];hashes=local_model_hashes(source)
    assert hashes==signature['model_files_sha256']
    records={s:[r for r in cache['records'] if r['split']==s] for s in ('train','val','test')}
    # Reuse train-only normalization, not test statistics, from the frozen baseline.
    previous=torch.load(ROOT/'runs/forecast_dinov3/transformer_seed42/best.pt',map_location='cpu',weights_only=False)
    model=FineTuneModel(source,previous['mean'],previous['std'],args.last_blocks).cuda()
    del cache
    samples={s['id']:s for s in m['samples']}
    loaders={s:DataLoader(SequenceCrops(records[s],samples,signature),batch_size=args.batch,
        shuffle=s=='train',num_workers=0,pin_memory=True) for s in ('train','val','test')}
    backbone_params=[p for p in model.backbone.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':backbone_params,'lr':args.backbone_lr},
        {'params':model.head.parameters(),'lr':args.head_lr}],weight_decay=.01)
    params=[p for p in model.parameters() if p.requires_grad]
    # Explicit gradient/update check on real data, then restore parameters and RNG before training.
    initial=trainable_snapshot(model)
    frozen_probe=model.backbone.embeddings.patch_embeddings.weight.detach().clone()
    model.train();x,y=next(iter(loaders['train']))
    torch.cuda.reset_peak_memory_stats()
    loss=nn.functional.binary_cross_entropy_with_logits(model(x.cuda()),y.float().cuda());loss.backward()
    assert all(p.grad is None for p in model.backbone.parameters() if not p.requires_grad)
    grad_norm=float(torch.stack([p.grad.detach().float().norm() for p in backbone_params if p.grad is not None]).norm())
    assert math.isfinite(grad_norm) and grad_norm>0
    nn.utils.clip_grad_norm_(params,1.);optimizer.step();optimizer.zero_grad(set_to_none=True)
    changed=max(float((p.detach().cpu()-initial[k]).abs().max()) for k,p in model.named_parameters() if k.startswith('backbone.') and p.requires_grad)
    assert changed>0 and torch.equal(frozen_probe,model.backbone.embeddings.patch_embeddings.weight)
    smoke=dict(backbone_gradient_norm=grad_norm,backbone_max_parameter_update=changed,
        frozen_embedding_unchanged=True,trainable_backbone_parameters=sum(p.numel() for p in backbone_params),
        trainable_head_parameters=sum(p.numel() for p in model.head.parameters()),
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,passed=True)
    save_json(out/'gradient_check.json',smoke);print('Gradient check:',smoke,flush=True)
    if args.smoke_only:return
    model.load_state_dict(initial,strict=False);optimizer.state.clear();seed_all(args.seed)
    steps_per_epoch=math.ceil(len(loaders['train'])/args.accumulation)
    total_steps=args.epochs*steps_per_epoch;warmup=2*steps_per_epoch
    def lr_factor(step):
        if step<warmup:return (step+1)/warmup
        return .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    config=dict(**vars(args),source=source,source_hashes=hashes,signature=signature,
        train_views=len(records['train']),trainable_backbone_parameters=smoke['trainable_backbone_parameters'],
        trainable_head_parameters=smoke['trainable_head_parameters'],effective_batch=args.batch*args.accumulation,
        head_initialization='fresh seed42; not resumed from overconfident frozen head',
        selection='validation AP only',normalization='fixed train-only frozen-backbone statistics',
        loss='BCEWithLogitsLoss, no label smoothing',torch=torch.__version__,gpu=torch.cuda.get_device_name())
    save_json(out/'config.json',config)
    history=[];best=-1.;best_epoch=0;start=time.time();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,args.epochs+1):
        epoch_start=time.time();model.train();total_loss=0.;seen=0
        optimizer.zero_grad(set_to_none=True)
        for i,(x,y) in enumerate(loaders['train']):
            x=x.cuda(non_blocking=True);y=y.float().cuda()
            logits=model(x);loss_sum=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='sum')
            # Divide by the exact sample count of this accumulation group, including its short final batch.
            group_start=(i//args.accumulation)*args.accumulation*args.batch
            group_n=min(args.accumulation*args.batch,len(records['train'])-group_start)
            (loss_sum/group_n).backward()
            total_loss+=float(loss_sum.detach());seen+=len(y)
            if (i+1)%args.accumulation==0 or i+1==len(loaders['train']):
                nn.utils.clip_grad_norm_(params,1.);optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            if (i+1)%150==0:print(f'epoch={epoch} batch={i+1}/{len(loaders["train"])} loss={total_loss/seen:.4f}',flush=True)
        yv,pv,val_loss=predict(model,loaders['val']);apv=float(average_precision_score(yv,pv))
        h=dict(epoch=epoch,train_loss=total_loss/seen,val_loss=val_loss,val_AP=apv,
            val_brier=float(np.mean((pv-yv)**2)),seconds=time.time()-epoch_start,
            backbone_lr=optimizer.param_groups[0]['lr'],head_lr=optimizer.param_groups[1]['lr'])
        history.append(h)
        if apv>best+1e-6:
            best=apv;best_epoch=epoch
            torch.save(dict(parameters=trainable_snapshot(model),epoch=epoch,val_AP=apv,config=config),out/'training_best.pt')
        torch.save(dict(parameters=trainable_snapshot(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            epoch=epoch,history=history,config=config,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),out/'last.pt')
        save_json(out/'history.json',history)
        save_json(out/'status.json',dict(status='training',epoch=epoch,best_epoch=best_epoch,best_val_AP=best,
            seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
        print(f'EPOCH {epoch}: train_loss={h["train_loss"]:.4f} val_loss={val_loss:.4f} val_AP={apv:.4f} best={best_epoch} seconds={h["seconds"]:.1f}',flush=True)
        if epoch>=args.min_epochs and epoch-best_epoch>=args.patience:break
    best_state=torch.load(out/'training_best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(best_state['parameters'],strict=False);model.eval()
    yv,pv,_=predict(model,loaders['val']);threshold=select_threshold(yv,pv)
    result=dict(config=config,best_epoch=best_epoch,threshold=threshold,history=history,metrics={},
        seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    for s in ('val','test'):
        ys,ps,bce=predict(model,loaders[s]);result['metrics'][s]=metrics(ys,ps,threshold)
        result['metrics'][s+'_at_0.5']=metrics(ys,ps,.5)
        result['metrics'][s]['bce']=bce
        save_json(out/f'{s}_predictions.json',[dict(target_id=r['target_id'],sample_id=r['sample_id'],
            storm_id=r['storm_id'],label=int(y),probability=float(p)) for r,y,p in zip(records[s],ys,ps)])
    # Export the adapted backbone so existing feature extraction and annotation-free inference can load it.
    backbone_dir=out/'backbone';model.backbone.save_pretrained(backbone_dir,safe_serialization=True)
    new_hashes=local_model_hashes(backbone_dir);commit='local-sha256:'+fingerprint(new_hashes)
    new_signature=dict(signature,model=str(backbone_dir),model_files_sha256=new_hashes)
    checkpoint=dict(model={k:v.cpu() for k,v in model.head.state_dict().items()},feature_dim=1536,width=128,
        mode='transformer',mean=model.feature_mean.cpu(),std=model.feature_std.cpu(),threshold=threshold,
        best_epoch=best_epoch,seed=args.seed,feature_signature=new_signature,feature_model_commit=commit)
    torch.save(checkpoint,out/'best.pt');save_json(out/'results.json',result)
    save_json(out/'status.json',dict(status='completed',best_epoch=best_epoch,epochs=len(history),seconds=result['seconds']))
    print('COMPLETED',result['metrics'],flush=True)


if __name__=='__main__':main()

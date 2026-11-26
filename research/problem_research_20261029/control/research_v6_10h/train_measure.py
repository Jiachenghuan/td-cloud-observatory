"""Conditional empirical spectral distributions, with a marginal-only control.

Shared point encoder learns cross-channel/time relationships within 2-km query
locations. Aggregation remains on the original 16-km target cells. A hierarchical
context encoder conditions either direct coarse fractions or subpixel mixtures.
No independent 2-km ground-truth claim is made.
"""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_multiscale as base
import train_gprof as runner
old=base.old;HERE=Path(__file__).resolve().parent

def marginalize(x):
    b,c,_,_=x.shape
    v=x.reshape(b,c,65,8,65,8).permute(0,1,2,4,3,5).reshape(b,c,65,65,64)
    v=torch.cat([v[:,:-2].sort(-1).values,v[:,-2:]],1)
    return v.reshape(b,c,65,65,8,8).permute(0,1,2,4,3,5).reshape(b,c,520,520)

class MeasureNet(nn.Module):
    def __init__(self,cin,kind='direct',marginal=False,width=64):
        super().__init__();self.kind=kind;self.marginal=marginal
        self.point=nn.Sequential(nn.Conv2d(cin,32,1),nn.SiLU(),nn.Conv2d(32,32,1),nn.SiLU())
        self.context=base.ContextNet(cin*4+64,width,True,False)
        del self.context.head
        self.head=nn.Sequential(nn.Conv2d(width,4,1))
        if kind=='mixture':self.point_head=nn.Conv2d(32,4,1)
    def forward(self,x):
        x=x[:,:,:520,:520]
        stats=base.pool_inputs(x)
        if self.marginal:x=marginalize(x)
        point=self.point(x)
        distribution=torch.cat([F.avg_pool2d(point,8),F.max_pool2d(point,8)],1)
        net=self.context;y=net.local(net.stem(torch.cat([stats.to(distribution.dtype),distribution],1)));skips=[y]
        for block in net.down:y=block(y);skips.append(y)
        shape=y.shape;seq=y.flatten(2).transpose(1,2);q=net.ln(seq)
        seq=seq+net.attn(q,q,q,need_weights=False)[0];y=seq.transpose(1,2).reshape(shape)
        for block,skip in zip(net.up,reversed(skips[:-1])):y=block(torch.cat([F.interpolate(y,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        z=self.head(y).float()
        if self.kind=='direct':return z.softmax(1)
        logits=self.point_head(point).float()+z.repeat_interleave(8,-2).repeat_interleave(8,-1)
        return F.avg_pool2d(logits.softmax(1),8)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='wv_time');ap.add_argument('--kind',choices=['direct','mixture'],default='direct');ap.add_argument('--marginal',type=int,default=0);ap.add_argument('--loss',choices=['ce','mse'],default='ce');ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=2);ap.add_argument('--seed',type=int,default=base.SEED);a=ap.parse_args()
    name=f'{a.mode}_{a.kind}_marginal{a.marginal}_{a.loss}_s{a.seed}';out=HERE/'measure_v1'/name;out.mkdir(parents=True,exist_ok=True)
    plan=dict(**vars(a),architecture='Shared fine-location nonlinear spectral/temporal encoder, permutation-invariant learned distribution aggregation, spatial pyramid context, direct or conditional fine-mixture fraction head',control='marginal=1 independently sorts all signal/mask channels inside each 8x8 query block, preserving exact univariate moments but removing measured channel/time pairing; xy retained',input='Same 4-band 3-frame source and original 16km targets',selection='development G then MSE',retrospective_access=False)
    if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
    else:base.save(out/'PLAN.json',plan)
    runner.GprofComposition=lambda cin:MeasureNet(cin,a.kind,bool(a.marginal))
    s,d=old.scenes(a.mode);scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
    for fold in range(5):
        tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fpath=out/f'OOF_fold{fold}.npz'
        if fpath.exists():
            with np.load(fpath) as z:
                for ep in scores:scores[ep][take]=z[ep]
            continue
        def cb(net,ep):
            p=old.to_rows(s,va,old.predict(net,s,va));scores[str(ep)][take]=p[take]
            torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold,input_channels=s['X'].shape[1]),out/f'epoch{ep}_fold{fold}.pt')
        net=runner.train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache()
        np.savez_compressed(fpath,**{ep:p[take] for ep,p in scores.items()},tie=d['tie'][take]);print('FOLD_COMPLETE',name,fold,flush=True)
    results=[dict(epoch=int(ep),**old.metrics(d,p)) for ep,p in scores.items()];best=min(results,key=lambda q:(q['macro']['radial_G'],q['macro']['cell_MSE']))
    np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,parameters=sum(p.numel() for p in MeasureNet(s['X'].shape[1],a.kind,bool(a.marginal)).parameters()),wall_seconds=time.monotonic()-start,retrospective_access=False))
    print(json.dumps(dict(model=name,epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

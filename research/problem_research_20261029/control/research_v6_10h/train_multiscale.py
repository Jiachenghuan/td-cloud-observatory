"""Storm-separated coarse composition learning from temporal subpixel statistics.

Uses only the fixed v5 IR inputs. Sparse radar support enters losses/evaluation,
never the network. New architecture/loss comparisons are exploratory, not claims
of novelty. All development checkpoints and predictions remain available.
"""
import os
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys, json, argparse, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path.cwd(); HERE=Path(__file__).resolve().parent
V5=HERE.parent/'research_v5_temporal'
sys.path.insert(0,str(V5)); import train_composition as old
torch.set_num_threads(2)
SEED=2026110601

def save(path,obj):
    old.core.GATE.check()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    os.replace(temp,path)

def pool_inputs(x):
    # Preserve subpixel heterogeneity, unlike single 16-km brightness averages.
    x=x[:,:,:520,:520]
    mean=F.avg_pool2d(x,8)
    std=(F.avg_pool2d(x*x,8)-mean*mean).clamp_min(0).sqrt()
    return torch.cat([mean,std,-F.max_pool2d(-x,8),F.max_pool2d(x,8)],1)

def data(mode,test=False):
    # Canonical loader checks row identity, radar reference support, fixed folds.
    s,d=old.scenes(mode,test)
    xx=[]
    with torch.no_grad():
        for i in range(0,len(s['X']),4):
            x=torch.as_tensor(s['X'][i:i+4].astype(np.float32),device='cuda')
            xx.append(pool_inputs(x).cpu().numpy().astype(np.float16))
    s['X']=np.concatenate(xx);del xx
    assert np.isfinite(s['X']).all()
    return s,d

class Residual(nn.Module):
    def __init__(self,c,dilation=1):
        super().__init__()
        self.net=nn.Sequential(nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,c,3,padding=dilation,dilation=dilation),nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x):return x+self.net(x)

class ContextNet(nn.Module):
    def __init__(self,cin,width=64,context=True,hierarchical=False):
        super().__init__(); self.context=context;self.hierarchical=hierarchical
        self.stem=nn.Conv2d(cin,width,1)
        self.local=nn.Sequential(Residual(width),Residual(width))
        if context:
            self.down=nn.ModuleList([nn.Sequential(nn.Conv2d(width,width,3,stride=2,padding=1),Residual(width)) for _ in range(3)])
            self.attn=nn.MultiheadAttention(width,4,batch_first=True)
            self.ln=nn.LayerNorm(width)
            self.up=nn.ModuleList([nn.Sequential(nn.Conv2d(width*2,width,1),Residual(width)) for _ in range(3)])
        self.head=nn.Conv2d(width,4,1)
    def forward(self,x):
        x=self.local(self.stem(x))
        if self.context:
            skips=[x]
            for block in self.down:x=block(x);skips.append(x)
            shape=x.shape; seq=x.flatten(2).transpose(1,2); q=self.ln(seq)
            seq=seq+self.attn(q,q,q,need_weights=False)[0]; x=seq.transpose(1,2).reshape(shape)
            for block,skip in zip(self.up,reversed(skips[:-1])):
                x=block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        z=self.head(x).float()
        if self.hierarchical:
            rain=z[:,:1].sigmoid();typep=z[:,1:].softmax(1)
            return torch.cat([1-rain,rain*typep],1)
        return z.softmax(1)

def loss_parts(p,y,m,kind):
    denom=m.sum((1,2)).clamp_min(1)
    mse=(((p-y)**2).mean(1)*m).sum((1,2))/denom
    ce=(-(y*p.clamp_min(1e-7).log()).sum(1)*m).sum((1,2))/denom
    if kind=='ce':return ce
    if kind=='mse':return 4*mse
    # Multiscale fraction constraints supervise conditional composition at several
    # aggregation scales, with masked denominators. No unobserved target fill.
    reg=[]
    for k in [4,8,16]:
        count=F.avg_pool2d(m[:,None],k,stride=max(k//2,1))*k*k
        residual=F.avg_pool2d((p-y)*m[:,None],k,stride=max(k//2,1))*k*k/count.clamp_min(1)
        valid=count>=max(4,k*k*.2)
        rr=(residual.square().mean(1,keepdim=True)*valid).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)
        reg.append(rr)
    return 4*mse+4*torch.stack(reg).mean(0)

def train(s,tr,args,epochs,seed,callback):
    rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=ContextNet(s['X'].shape[1],args.width,args.context,args.hierarchical).cuda()
    counts={str(st):sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])}
    weights=np.array([1/counts[str(s['storm'][i])] for i in tr],np.float32);weights/=weights.mean()
    wm=dict(zip(tr,weights))
    prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=weights)
    bias=np.log(np.clip(prior,1e-6,1))
    if args.hierarchical:bias=np.r_[np.log((1-prior[0])/prior[0]),np.log(np.clip(prior[1:]/(1-prior[0]),1e-6,1))]
    with torch.no_grad():net.head.bias.copy_(torch.tensor(bias,device='cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00003)
    x=torch.tensor(s['X'],device='cuda').float();y=torch.tensor(s['Y'],device='cuda');m=torch.tensor(s['M'],device='cuda')
    start=time.monotonic()
    for ep in range(1,epochs+1):
        net.train();order=rng.permutation(tr);losses=[]
        for j in range(0,len(order),args.batch):
            ids=order[j:j+args.batch];a,b,c=x[ids],y[ids],m[ids];k=int(rng.integers(4))
            flip=bool(rng.integers(2))
            if getattr(args,'geometry',0):
                from train_parallax import rotate
                a=rotate(a,k,flip,False);b,c=[torch.rot90(v,k,(-2,-1)) for v in [b,c]]
                if flip:b,c=[v.flip(-1) for v in [b,c]]
            else:
                a,b,c=[torch.rot90(v,k,(-2,-1)) for v in [a,b,c]]
                if flip:a,b,c=[v.flip(-1) for v in [a,b,c]]
            if getattr(args,'flow_vectors',0):
                from flow_augmentation import components
                a=components(a,k,flip)
            w=torch.tensor([wm[i] for i in ids],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):p=net(a)
            loss=(loss_parts(p,b,c,args.loss)*w).mean()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
        sched.step()
        if ep in args.checkpoints or ep==epochs:
            old.core.GATE.check();callback(net,ep,x)
        if ep%20==0:print(json.dumps(dict(epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start,1))),flush=True)
    return net

def predict(net,x,ids):
    net.eval();pp=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for j in range(0,len(ids),8):pp.append(net(x[ids[j:j+8]]).cpu().numpy())
    return np.concatenate(pp)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='wv_time');ap.add_argument('--loss',choices=['ce','mse','multiscale'],default='mse');ap.add_argument('--width',type=int,default=64);ap.add_argument('--context',type=int,default=1);ap.add_argument('--hierarchical',type=int,default=0);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--seed',type=int,default=SEED);ap.add_argument('--final',action='store_true');a=ap.parse_args()
    name=f'{a.mode}_{a.loss}_C{a.context}_H{a.hierarchical}_w{a.width}_s{a.seed}'
    out=HERE/'multiscale_v1'/name;out.mkdir(parents=True,exist_ok=True);old.core.GATE.check()
    if a.final:raise NotImplementedError('Full fit added after development selection; no retrospective access during search.')
    plan=dict(**vars(a),task='4 class fractions on fixed known support',architecture='8x8 mean/std/min/max -> local residual encoder -> optional spatial pyramid and coarse attention -> direct coarse fractions',inputs='Same original v5 observations; no reference mask input',selection='minimum development radial G then four-class MSE',folds='original40storm5fold',seed_policy='same seed/fold across variants',retrospective_access=False)
    if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
    else:save(out/'PLAN.json',plan)
    s,d=data(a.mode);scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
    for fold in range(5):
        tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fpath=out/f'OOF_fold{fold}.npz'
        if fpath.exists():
            with np.load(fpath) as z:
                for ep in scores:scores[ep][take]=z[ep]
            continue
        def cb(net,ep,x):
            p=old.to_rows(s,va,predict(net,x,va));scores[str(ep)][take]=p[take]
            torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold,input_channels=s['X'].shape[1]),out/f'epoch{ep}_fold{fold}.pt')
        net=train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache()
        np.savez_compressed(fpath,**{ep:p[take] for ep,p in scores.items()},tie=d['tie'][take])
        print('FOLD_COMPLETE',name,fold,flush=True)
    results=[dict(epoch=int(ep),**old.metrics(d,p)) for ep,p in scores.items()]
    best=min(results,key=lambda q:(q['macro']['radial_G'],q['macro']['cell_MSE']))
    np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    params=sum(p.numel() for p in ContextNet(s['X'].shape[1],a.width,a.context,a.hierarchical).parameters())
    save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,parameters=params,wall_seconds=time.monotonic()-start,retrospective_access=False))
    print(json.dumps(dict(model=name,selected_epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

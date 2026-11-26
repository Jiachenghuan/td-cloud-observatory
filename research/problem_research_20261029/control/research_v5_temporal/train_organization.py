"""Coarse feature-field organization model; fixed storm folds, feature-only inference."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,argparse,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_composition as tc
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent;core=tc.core
sys.path.insert(0,str(BASE/'control/research_v3'));from scene_features import scene_inputs
OUT=HERE/'organization_v1';CHECKPOINTS=[60,120,240];torch.set_num_threads(2)

def build_current():
    core.GATE.check();(OUT/'features').mkdir(parents=True,exist_ok=True)
    with np.load(BASE/'control/sprint3h_v2/DEVELOPMENT_BANK_v1.npz') as z:cells=z['grid_circle_cells'].copy()
    ready=json.loads((BASE/'control/research_v3/microtexture_v1/READY.json').read_text())
    for i,r in enumerate(ready['source_files']):
        dst=OUT/'features'/f"{r['pass_id']}.npz"
        if dst.exists():continue
        temporal=HERE/'temporal_inputs_v1/passes'/dst.name
        if temporal.exists():
            with np.load(temporal) as z:x=z['Xtime'][:,732:1098].copy()
        else:
            with np.load(Path.cwd()/r['file']) as z:x,_,_,_=scene_inputs(z['IR_subcell_K_all_circle'],z['subcell_IR_valid'],cells)
        np.savez_compressed(dst,X=x,cells=cells)
        if i%10==0:print(json.dumps(dict(current_features_done=i+1,total=74)),flush=True)

def data(mode):
    s,d=tc.scenes(mode);pids=s['pass_id'];del s['X']
    bank=OUT/f'{mode}_field.npy';identity=OUT/f'{mode}_field_passes.npy'
    if bank.exists() and identity.exists():
        np.testing.assert_array_equal(np.load(identity),pids);s['X']=np.load(bank,mmap_mode='r')
        s['I']=np.stack([np.isfinite(a).all(0) for a in s['X']]).astype(np.float32);return s,d
    core.GATE.check();field=None
    for i,pid in enumerate(pids):
        if mode=='current':path=OUT/'features'/f'{pid}.npz';key='X'
        else:path=HERE/'temporal_inputs_v1/passes'/f'{pid}.npz';key='Xtime' if mode=='time' else 'Xmotion'
        with np.load(path) as z:x=z[key].copy();cells=z['cells'].copy()
        if field is None:field=np.lib.format.open_memmap(bank,mode='w+',dtype=np.float32,shape=(len(pids),x.shape[1],65,65))
        # Keep physical engineered fields in float32: some feature magnitudes exceed float16.
        a=np.full((x.shape[1],4225),np.nan,np.float32);a[:,cells]=x.T;field[i]=a.reshape(-1,65,65)
    field.flush();del field;np.save(identity,pids);s['X']=np.load(bank,mmap_mode='r')
    s['I']=np.stack([np.isfinite(a).all(0) for a in s['X']]).astype(np.float32)
    return s,d

class FieldNet(nn.Module):
    def __init__(self,n,context,width=64):
        super().__init__();self.context=context
        self.local=nn.Sequential(nn.Conv2d(n,width,1),nn.GELU(),nn.Conv2d(width,width,1),nn.GELU())
        if context:
            self.spatial=nn.ModuleList([nn.Sequential(nn.Conv2d(width,width,3,padding=d,dilation=d),nn.GroupNorm(8,width),nn.GELU(),nn.Conv2d(width,width,1)) for d in [1,2,4]])
            self.head=nn.Sequential(nn.Conv2d(width*3,width,1),nn.GELU(),nn.Conv2d(width,4,1))
        else:self.head=nn.Sequential(nn.Conv2d(width,width,1),nn.GELU(),nn.Conv2d(width,4,1))
        yy,xx=np.mgrid[-32:33,-32:33];r=np.hypot(yy*16,xx*16)
        rings=np.stack([(r>=lo)&((r<lo+100) if lo<400 else r<=500) for lo in range(0,500,100)]).astype(np.float32)
        self.register_buffer('rings',torch.tensor(rings))
    def forward(self,x):
        mask=x[:,-1:];h=self.local(x)*mask
        if self.context:
            for b in self.spatial:h=(h+b(h))*mask
            m=self.rings[None]*mask;means=torch.einsum('bchw,brhw->bcr',h,m)/m.sum((2,3)).clamp_min(1)[:,None]
            annular=torch.einsum('bcr,rhw->bchw',means,self.rings)
            global_mean=(h.sum((2,3),keepdim=True)/mask.sum((2,3),keepdim=True).clamp_min(1)).expand_as(h)
            h=torch.cat([h,annular,global_mean],1)
        return self.head(h).float().softmax(1)

def normalize(s,tr):
    # Only image-derived fields from training storms, no labels or held-out distribution.
    c=s['X'].shape[1];count=np.zeros(c);total=np.zeros(c);squares=np.zeros(c)
    for i in tr:
        a=s['X'][i].reshape(c,-1).astype(np.float64);ok=np.isfinite(a);a=np.where(ok,a,0)
        count+=ok.sum(1);total+=a.sum(1);squares+=(a*a).sum(1)
    mu=total/np.maximum(count,1);sd=np.sqrt(np.maximum(squares/np.maximum(count,1)-mu*mu,0));sd=np.where(sd>1e-5,sd,1)
    x=np.zeros((len(s['X']),c+1,65,65),np.float16)
    for i,a in enumerate(s['X']):x[i,:c]=np.nan_to_num(np.clip((a-mu[:,None,None])/sd[:,None,None],-8,8));x[i,c]=s['I'][i]
    return x,mu,sd

def run(mode,context,lam,width):
    core.GATE.check();s,d=data(mode);name=f'{mode}_{"context" if context else "local"}_w{width}_R{lam:g}';out=OUT/name;out.mkdir(parents=True,exist_ok=True)
    core.save(out/'PLAN.json',dict(mode=mode,context=context,width=width,radial_weight=lam,loss='four-class Brier/MSE + lambda observed-support C/S radial MAE',epochs=240,checkpoints=CHECKPOINTS,training_seed=2026110507,selection='old40 G then cellMSE',augmentation='none; features contain directional texture and radial position',test_access=False))
    scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in CHECKPOINTS};start=time.monotonic()
    for fold in range(5):
        ck=out/f'OOF_fold{fold}.npz';idx=d['fold']==fold
        if ck.exists():
            with np.load(ck) as z:
                for ep in CHECKPOINTS:scores[str(ep)][idx]=z[str(ep)]
            continue
        tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);x,mu,sd=normalize(s,tr)
        rng=np.random.default_rng(2026110507+fold);torch.manual_seed(2026110507+fold);torch.cuda.manual_seed_all(2026110507+fold)
        model=FieldNet(x.shape[1],context,width).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,240,eta_min=.00001)
        cnt={st:sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])};weights=np.array([1/cnt[st] if st in cnt else 1 for st in s['storm']]);weights/=weights[tr].mean()
        rings=torch.tensor(s['R'],device='cuda');t=time.monotonic()
        for ep in range(1,241):
            model.train();order=rng.permutation(tr);losses=[]
            for j in range(0,len(order),8):
                ids=order[j:j+8];xx=torch.tensor(x[ids],device='cuda');y=torch.tensor(s['Y'][ids],device='cuda');m=torch.tensor(s['M'][ids],device='cuda');w=torch.tensor(weights[ids],device='cuda',dtype=torch.float32)
                with torch.autocast('cuda',dtype=torch.bfloat16):p=model(xx)
                cell=(((p-y)**2).mean(1)*m).sum((1,2))/m.sum((1,2))
                rm=m[:,None]*rings[None];n=rm.sum((2,3));ok=n>=10
                re=torch.einsum('bkhw,brhw->brk',p-y,rm)/n.clamp_min(1)[:,:,None]
                radial=(re[:,:,[1,2]].abs().mean(2)*ok).sum(1)/ok.sum(1).clamp_min(1)
                loss=((cell+lam*radial)*w).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
            sched.step()
            if ep in CHECKPOINTS:
                core.GATE.check();model.eval();pp=[]
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    for j in range(0,len(va),8):pp.append(model(torch.tensor(x[va[j:j+8]],device='cuda')).cpu().numpy())
                pred=tc.to_rows(s,va,np.concatenate(pp));scores[str(ep)][idx]=pred[idx]
                torch.save(dict(model=model.state_dict(),mu=mu,sd=sd,mode=mode,context=context,width=width,epoch=ep,channels=x.shape[1]),out/f'epoch{ep}_fold{fold}.pt')
            if ep%30==0:print(json.dumps(dict(name=name,fold=fold,epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-t,1))),flush=True)
        np.savez_compressed(ck,**{str(ep):scores[str(ep)][idx] for ep in CHECKPOINTS});del model,x;torch.cuda.empty_cache()
    results=[dict(epoch=int(ep),**tc.metrics(d,p)) for ep,p in scores.items()];best=min(results,key=lambda v:(v['macro']['radial_G'],v['macro']['cell_MSE']))
    np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    result=dict(name=name,status='COMPLETE_OLD40_OOF',results=results,selected_epoch=best['epoch'],best_macro=best['macro'],actual_fits=5,wall_seconds=time.monotonic()-start,test_access=False)
    core.save(out/'RESULT.json',result);print(json.dumps(dict(name=name,selected_epoch=best['epoch'],best_macro=best['macro'])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--build',action='store_true');ap.add_argument('--mode',default='current');ap.add_argument('--context',action='store_true');ap.add_argument('--radial',type=float,default=0);ap.add_argument('--width',type=int,default=64);a=ap.parse_args()
    if a.build:build_current()
    else:run(a.mode,a.context,a.radial,a.width)

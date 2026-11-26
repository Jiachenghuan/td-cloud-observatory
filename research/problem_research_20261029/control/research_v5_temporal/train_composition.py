"""Four-class composition and known-support radial objectives, storm-separated OOF."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,argparse,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path.cwd();BASE=ROOT/'research/problem_research_20261029';HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'design/research_v3'));import v3_core as core
sys.path.insert(0,str(BASE/'control/research_v4_benchmarks'));from train_scene_unet import Block
torch.set_num_threads(2)
SEED=2026110506;MAX_EPOCHS=120;CHECKPOINTS=(30,60,120)

def input_spec(mode):
    if mode.startswith('wv_'):
        key=mode.removeprefix('wv_');return 'wv_temporal_inputs_v1',('time' if key=='current' else key),([8,9,10,11,14,17,18,19] if key=='current' else None)
    if mode.startswith('short_'):
        key=mode.removeprefix('short_');return 'short_temporal_inputs_v1',('time' if key=='current' else key),([8,9,10,11,12,13] if key=='current' else None)
    return 'temporal_inputs_v1',mode,None

def rows(test=False):
    path=BASE/('execution/research_v3/independent_source_cohort_v1/sealed_reference/confirmation_bank_v1.npz' if test else 'design/research_v3/development_v1/DEVELOPMENT_40STORM_v1.npz')
    with np.load(path) as z:return {k:z[k].copy() for k in ['Yclasses','Y','storm','pass_id','tie','xy']+([] if test else ['fold'])}

def scenes(mode='current',test=False):
    path=BASE/'control/research_v4_benchmarks/scene_unet_v1'/('TEST_SCENES.npz' if test else 'DEV_SCENES.npz')
    with np.load(path) as z:s={k:z[k].copy() for k in ['X','M','pass_id','storm','fold','row_scene','row_cell']}
    d=rows(test);assert len(d['Y'])==len(s['row_cell'])
    if mode!='current':
        folder,key,channels=input_spec(mode)
        p=HERE/folder/f'{key}_{"test" if test else "dev"}.npz'
        with np.load(p) as z:pids=z['pass_id'].copy();xx=z['X'].copy()
        if channels is not None:xx=xx[:,channels].copy()
        keep=np.flatnonzero(np.isin(s['pass_id'],pids));np.testing.assert_array_equal(s['pass_id'][keep],pids)
        take=np.isin(s['row_scene'],keep);remap=np.full(len(s['pass_id']),-1,int);remap[keep]=np.arange(len(keep))
        s['row_scene']=remap[s['row_scene'][take]];s['row_cell']=s['row_cell'][take]
        for k in ['M','pass_id','storm','fold']:s[k]=s[k][keep]
        s['X']=xx;d={k:v[take] for k,v in d.items()}
    y=np.zeros((len(s['X']),4,4225),np.float32)
    for i in range(len(s['X'])):
        ix=np.flatnonzero(s['row_scene']==i)
        assert (d['pass_id'][ix]==s['pass_id'][i]).all()
        for k in range(4):y[i,k,s['row_cell'][ix]]=d['Yclasses'][ix,k]
    s['Y']=y.reshape(-1,4,65,65)
    np.testing.assert_allclose(s['Y'].sum(1),s['M'],atol=1e-6)
    assert s['X'].shape[-2:]==(528,528)
    yy,xx=np.mgrid[-32:33,-32:33];r=np.hypot(yy*16,xx*16)
    s['R']=np.stack([((r>=lo)&(r<(lo+100) if lo<400 else r<=500)).astype(np.float32) for lo in range(0,500,100)])
    return s,d

def metrics(d,p):
    assert p.shape==(len(d['Y']),4) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
    perpass=[];r=np.hypot(d['xy'][:,0],d['xy'][:,1])
    for pid in np.unique(d['pass_id']):
        ix=np.flatnonzero(d['pass_id']==pid);y=d['Yclasses'][ix];pred=p[ix];err=pred-y
        v=dict(pass_id=str(pid),storm=str(d['storm'][ix[0]]),cell_MSE=float(np.mean(err**2)),cell_MAE=float(np.mean(abs(err))),soft_CE=float(np.mean(-(y*np.log(np.clip(pred,1e-7,1))).sum(1))),class_MSE=np.mean(err**2,axis=0).tolist(),class_MAE=np.mean(abs(err),axis=0).tolist(),mean_composition_absolute_error=np.abs(err.mean(0)).tolist())
        rings=[];rc=[]
        for lo in range(0,500,100):
            take=(r[ix]>=lo)&((r[ix]<lo+100) if lo<400 else (r[ix]<=500));n=int(take.sum())
            if n>=10:rc.append(abs(pred[take].mean(0)-y[take].mean(0)))
            rings.append(dict(lower_km=lo,n=n,valid=n>=10))
        assert rc
        rr=np.mean(rc,axis=0);v.update(radial_class_MAE=rr.tolist(),radial_G=float(rr[[1,2]].mean()),radial_all4_MAE=float(rr.mean()),rings=rings)
        perpass.append(v)
    scalar=['cell_MSE','cell_MAE','soft_CE','radial_G','radial_all4_MAE'];vector=['class_MSE','class_MAE','mean_composition_absolute_error','radial_class_MAE'];perstorm=[]
    for sid in np.unique(d['storm']):
        q=[v for v in perpass if v['storm']==sid];v=dict(storm=str(sid))
        for k in scalar:v[k]=float(np.mean([x[k] for x in q]))
        for k in vector:v[k]=np.mean([x[k] for x in q],axis=0).tolist()
        perstorm.append(v)
    macro={k:float(np.mean([x[k] for x in perstorm])) for k in scalar}
    macro.update({k:np.mean([x[k] for x in perstorm],axis=0).tolist() for k in vector})
    return dict(macro=macro,perstorm=perstorm,perpass=perpass)

class CompositionUNet(nn.Module):
    def __init__(self,channels,width=16):
        super().__init__();ch=[width*2**i for i in range(5)]
        self.down=nn.ModuleList([Block(channels if i==0 else ch[i-1],c) for i,c in enumerate(ch)])
        self.up=nn.ModuleList([Block(ch[i]+ch[i-1],ch[i-1]) for i in range(4,0,-1)])
        self.head=nn.Conv2d(width,4,1)
    def forward(self,x):
        skips=[]
        for i,b in enumerate(self.down):x=b(x if i==0 else F.max_pool2d(x,2));skips.append(x)
        for b,s in zip(self.up,reversed(skips[:-1])):x=b(torch.cat([F.interpolate(x,size=s.shape[-2:],mode='bilinear',align_corners=False),s],1))
        return F.avg_pool2d(torch.softmax(self.head(x).float(),1)[:,:,:520,:520],8)

def batch(s,ids,rng=None):
    x=s['_Xgpu'][ids].float() if '_Xgpu' in s else torch.tensor(s['X'][ids].astype(np.float32),device='cuda')
    y=torch.tensor(s['Y'][ids],device='cuda');m=torch.tensor(s['M'][ids],device='cuda')
    # All bands/time slices/coordinates rotate together; radial partitions are D4-invariant.
    if rng is not None:
        k=int(rng.integers(4));flip=bool(rng.integers(2));x=torch.rot90(x[:,:,:520,:520],k,(-2,-1));y=torch.rot90(y,k,(-2,-1));m=torch.rot90(m,k,(-2,-1))
        if flip:x=x.flip(-1);y=y.flip(-1);m=m.flip(-1)
        x=F.pad(x,(0,8,0,8))
    return x,y,m

def predict(model,s,ids):
    model.eval();pp=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for j in range(0,len(ids),2):
            ii=ids[j:j+2];x=s['_Xgpu'][ii].float() if '_Xgpu' in s else torch.tensor(s['X'][ii].astype(np.float32),device='cuda');pp.append(model(x).cpu().numpy())
    return np.concatenate(pp)

def to_rows(s,ids,p):
    out=np.full((len(s['X']),4225,4),np.nan,np.float32);out[ids]=p.transpose(0,2,3,1).reshape(-1,4225,4)
    return out[s['row_scene'],s['row_cell']]

def train(s,tr,lam,width,epochs,seed,callback):
    if '_Xgpu' not in s:
        # Reuse identical float16 source pixels; avoid copying each full image from CPU every step.
        s['_Xgpu']=torch.tensor(s['X'],device='cuda')
    rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=CompositionUNet(s['X'].shape[1],width).cuda();cnt={str(st):int(sum(s['storm'][tr]==st)) for st in np.unique(s['storm'][tr])}
    ww=np.array([1/cnt[str(s['storm'][i])] for i in tr]);ww/=ww.mean();wm=dict(zip(tr,ww))
    prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=ww)
    with torch.no_grad():net.head.bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),dtype=torch.float32,device='cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=MAX_EPOCHS,eta_min=.00005)
    rings=torch.tensor(s['R'],device='cuda');t=time.monotonic()
    for ep in range(1,epochs+1):
        net.train();order=rng.permutation(tr);ls=[]
        for j in range(0,len(order),2):
            ids=order[j:j+2];x,y,m=batch(s,ids,rng);w=torch.tensor([wm[i] for i in ids],dtype=torch.float32,device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x)
            ce=(-(y*torch.log(p.clamp_min(1e-7))).sum(1)*m).sum((1,2))/m.sum((1,2))
            if lam:
                mask=m[:,None]*rings[None];count=mask.sum((2,3));valid=count>=10
                # Reference support masks define only training targets/losses, never features.
                diff=torch.einsum('bkhw,brhw->brk',p-y,mask)/count.clamp_min(1)[:,:,None]
                radial=(diff[:,:,[1,2]].abs().mean(2)*valid).sum(1)/valid.sum(1).clamp_min(1)
                loss=((ce+lam*radial)*w).mean()
            else:loss=(ce*w).mean()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();ls.append(float(loss.detach()))
        sched.step()
        if ep in CHECKPOINTS or ep==epochs:core.GATE.check();callback(net,ep)
        if ep%10==0:print(json.dumps(dict(epoch=ep,lambda_radial=lam,scenes=len(tr),loss=np.mean(ls),elapsed=round(time.monotonic()-t,1))),flush=True)
    return net

def run_cv(mode,lam,width):
    core.GATE.check();s,d=scenes(mode);name=f'{mode}_w{width}_R{lam:g}';out=HERE/'neural_v1'/name;out.mkdir(parents=True,exist_ok=True)
    plan=dict(input_mode=mode,width=width,radial_weight=lam,epochs=MAX_EPOCHS,checkpoints=CHECKPOINTS,seed=SEED,folds='original old40 storm5fold',loss='soft4classCE plus lambda*radial absolute fraction error of stratiform/class2 on covered rings',same_input_baseline='lambda0 same architecture; RF/HGB and temporalRF use same available input observations',test_used=False)
    core.save(out/'PLAN.json',plan);scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in CHECKPOINTS};start=time.monotonic()
    for fold in range(5):
        tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);mask=d['fold']==fold
        ck=out/f'OOF_fold{fold}.npz'
        if ck.exists():
            with np.load(ck) as z:
                for ep in CHECKPOINTS:scores[str(ep)][mask]=z[str(ep)]
            continue
        def cb(model,ep):
            pred=to_rows(s,va,predict(model,s,va));assert np.isfinite(pred[mask]).all();scores[str(ep)][mask]=pred[mask]
            torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},width=width,input_channels=s['X'].shape[1],epoch=ep,lambda_radial=lam,mode=mode,fold=fold),out/f'epoch{ep}_fold{fold}.pt')
        net=train(s,tr,lam,width,MAX_EPOCHS,SEED+fold,cb);del net;torch.cuda.empty_cache()
        np.savez_compressed(ck,**{str(ep):scores[str(ep)][mask] for ep in CHECKPOINTS})
    results=[]
    for ep,p in scores.items():results.append(dict(name=name+f'_e{ep}',epoch=int(ep),**metrics(d,p)))
    np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    best=min(results,key=lambda v:(v['macro']['radial_G'],v['macro']['cell_MSE']))
    core.save(out/'RESULT.json',dict(status='COMPLETE_OLD40_OOF',results=results,selected_epoch=best['epoch'],best_macro=best['macro'],actual_fits=5,wall_seconds=time.monotonic()-start,parameters=sum(p.numel() for p in CompositionUNet(s['X'].shape[1],width).parameters()),test_access=False))
    print(json.dumps(dict(name=name,selected_epoch=best['epoch'],best_macro=best['macro'])),flush=True)

def run_final(mode,lam,width):
    out=HERE/'neural_v1'/f'{mode}_w{width}_R{lam:g}';result=json.loads((out/'RESULT.json').read_text());ep=result['selected_epoch']
    core.save(out/'FINAL_SELECTION.json',dict(epoch=ep,criterion='old40 OOF radial_G then cell_MSE',exposed40='retrospective only; not independent confirmation'))
    s,d=scenes(mode);tr=np.arange(len(s['X']))
    def cb(net,e):
        if e==ep:torch.save(dict(model=net.state_dict(),width=width,input_channels=s['X'].shape[1],epoch=ep,mode=mode),out/'FINAL_MODEL.pt')
    net=train(s,tr,lam,width,ep,SEED+100,cb);del s
    test,dt=feature_scenes(mode);ids=np.arange(len(test['X']));pred=to_rows(test,ids,predict(net,test,ids))
    np.savez_compressed(out/'RETRO_PREDICTIONS.npz',pred=pred,storm=dt['storm'],pass_id=dt['pass_id'],tie=dt['tie'])
    target=rows(True);take=np.isin(target['tie'],dt['tie']);target={k:v[take] for k,v in target.items()}
    np.testing.assert_array_equal(target['tie'],dt['tie']);evaluation=metrics(target,pred)
    core.save(out/'RETRO_RESULT.json',dict(status='COMPLETE_RETROSPECTIVE',selected_epoch=ep,predictions_saved_before_target_attachment=True,**evaluation))
    print(json.dumps(dict(final=out.name,**evaluation['macro'])),flush=True)

def feature_scenes(mode):
    # Explicit feature-only path: never reads radar targets or reference masks.
    with np.load(BASE/'control/research_v4_benchmarks/scene_unet_v1/TEST_SCENES.npz') as z:s={k:z[k].copy() for k in ['X','pass_id','row_scene','row_cell']}
    with np.load(BASE/'control/research_v3/CONFIRMATION_INPUTS_v1.npz') as z:d={k:z[k].copy() for k in ['storm','pass_id','tie','xy']}
    if mode!='current':
        folder,key,channels=input_spec(mode)
        with np.load(HERE/folder/f'{key}_test.npz') as z:pids=z['pass_id'].copy();xx=z['X'].copy()
        if channels is not None:xx=xx[:,channels].copy()
        keep=np.flatnonzero(np.isin(s['pass_id'],pids));np.testing.assert_array_equal(s['pass_id'][keep],pids)
        take=np.isin(s['row_scene'],keep);remap=np.full(len(s['pass_id']),-1,int);remap[keep]=np.arange(len(keep))
        s['row_scene']=remap[s['row_scene'][take]];s['row_cell']=s['row_cell'][take];s['pass_id']=pids;s['X']=xx;d={k:v[take] for k,v in d.items()}
    return s,d

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='current',choices=['current','time','motion','short_current','short_time','short_motion','wv_current','wv_time','wv_motion']);ap.add_argument('--radial',type=float,default=0);ap.add_argument('--width',type=int,default=16);ap.add_argument('--final',action='store_true');args=ap.parse_args()
    (run_final if args.final else run_cv)(args.mode,args.radial,args.width)

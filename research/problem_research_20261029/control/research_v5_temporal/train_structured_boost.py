"""Projected functional gradient boosting with coupled support-aware radial loss.

No diagonal-Hessian fiction: fit the exact first derivative, then backtrack on
the full coupled training objective. Inference takes only image-derived X.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,argparse
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import joblib
import train_composition as tc
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent;core=tc.core
OUT=HERE/'structured_boost_v1';EPS=.01;STEPS=[40,80,160]

def project(a):
    a=np.asarray(a,np.float64);u=np.sort(a,axis=1)[:,::-1];cs=np.cumsum(u,axis=1)-1
    ok=u-cs/np.arange(1,5)>0;rho=ok.sum(1)-1;theta=cs[np.arange(len(a)),rho]/(rho+1)
    return np.maximum(a-theta[:,None],0)

def data(mode):
    d=tc.rows();path=BASE/'design/research_v3/representation_v1/DEVELOPMENT_X366_v1.npz'
    if mode=='current':
        with np.load(path) as z:x=z['X'].copy()
    else:
        path=HERE/('short_temporal_inputs_v1' if mode.startswith('short_') else 'temporal_inputs_v1')/'trees_dev.npz'
        assert (path.parent/'COMPLETE_dev.json').exists()
        with np.load(path) as z:
            take=np.isin(d['pass_id'],z['pass_id']);d={k:v[take] for k,v in d.items()}
            np.testing.assert_array_equal(d['tie'],z['tie']);x=z['Xtime' if mode.endswith('time') else 'Xmotion'].copy()
    return x,d

class Objective:
    def __init__(self,d,lam):
        self.y=d['Yclasses'].astype(np.float64);self.lam=lam;self.w=np.zeros(len(self.y));self.gid=np.full(len(self.y),-1,int);self.gw=[];self.count=[]
        storms=np.unique(d['storm']);r=np.hypot(*d['xy'].T)
        for st in storms:
            passes=np.unique(d['pass_id'][d['storm']==st]);pw=1/(len(storms)*len(passes))
            for pid in passes:
                ix=np.flatnonzero(d['pass_id']==pid);self.w[ix]=pw/len(ix);groups=[]
                for lo in range(0,500,100):
                    ii=ix[(r[ix]>=lo)&((r[ix]<lo+100) if lo<400 else r[ix]<=500)]
                    if len(ii)>=10:groups.append(ii)
                for ii in groups:self.gid[ii]=len(self.gw);self.gw.append(pw/len(groups)/2);self.count.append(len(ii))
        self.ok=self.gid>=0;self.gw=np.array(self.gw);self.count=np.array(self.count);self.ids=self.gid[self.ok]
        assert abs(self.w.sum()-1)<1e-12
    def residuals(self,p):
        e=p-self.y;ge=np.stack([np.bincount(self.ids,weights=e[self.ok,k],minlength=len(self.gw))/self.count for k in [1,2]],axis=1)
        return e,ge
    def loss(self,p):
        e,ge=self.residuals(p);return float(np.sum(self.w[:,None]*e*e)/4+self.lam*np.sum(self.gw[:,None]*(np.sqrt(ge*ge+EPS*EPS)-EPS)))
    def gradient(self,p):
        e,ge=self.residuals(p);g=self.w[:,None]*e/2
        if self.lam:
            gg=self.lam*self.gw[:,None]*ge/np.sqrt(ge*ge+EPS*EPS)/self.count[:,None]
            for j,k in enumerate([1,2]):g[self.ok,k]+=gg[self.ids,j]
        return g

def audit(d):
    rng=np.random.default_rng(1105);take=np.arange(min(len(d['Y']),1000));dd={k:v[take] for k,v in d.items()};obj=Objective(dd,.5)
    p=rng.dirichlet(np.ones(4)*4,len(take));v=rng.normal(size=p.shape);v-=v.mean(1)[:,None];h=1e-6
    analytical=float(np.sum(obj.gradient(p)*v));numeric=(obj.loss(p+h*v)-obj.loss(p-h*v))/(2*h)
    assert abs(analytical-numeric)<1e-7
    pp=project(rng.normal(size=p.shape));assert pp.min()>=0;np.testing.assert_allclose(pp.sum(1),1,atol=1e-12)
    core.save(OUT/'GRADIENT_AUDIT.json',dict(status='PASS',directional_derivative_analytic=analytical,finite_difference=numeric,absolute_error=abs(analytical-numeric),projection_simplex=True,optimizer='first-order functional descent with full coupled objective line search'))

def predict(bundle,x,steps):
    x=np.asarray(x,np.float32).copy();rr,cc=np.where(~np.isfinite(x));x[rr,cc]=bundle['medians'][cc]
    p=np.tile(bundle['prior'],(len(x),1))
    for lr,tree in bundle['trees'][:steps]:p=project(p+lr*tree.predict(x))
    return p

def run(mode,lam):
    core.GATE.check();OUT.mkdir(exist_ok=True);x,d=data(mode);audit(d);name=f'{mode}_R{lam:g}';out=OUT/name;out.mkdir(exist_ok=True)
    core.save(out/'PLAN.json',dict(mode=mode,lambda_radial=lam,objective='storm/pass/cell-weighted 4-class MSE + lambda storm/pass/eligible-ring/CS-weighted smooth absolute radial error',smooth_epsilon=EPS,tree=dict(max_depth=5,min_samples_leaf=64,max_features='sqrt'),learning_rate_cap=.5,steps=STEPS,selection='old40 G then cellMSE',same_structure_control='lambda0',prediction='image features only, simplex projection after each tree',test_access=False))
    preds={str(n):np.full((len(x),4),np.nan) for n in STEPS};start=time.monotonic()
    for fold in range(5):
        tr=np.flatnonzero(d['fold']!=fold);va=np.flatnonzero(d['fold']==fold);ck=out/f'OOF_fold{fold}.npz'
        if ck.exists():
            with np.load(ck) as z:
                for n in STEPS:preds[str(n)][va]=z[str(n)]
            continue
        tx=x[tr].copy();vx=x[va].copy();med=np.nanmedian(tx,axis=0);med=np.nan_to_num(med)
        for a in [tx,vx]:rr,cc=np.where(~np.isfinite(a));a[rr,cc]=med[cc]
        dd={k:v[tr] for k,v in d.items()};obj=Objective(dd,lam);prior=np.average(dd['Yclasses'],axis=0,weights=obj.w);p=np.tile(prior,(len(tr),1));pv=np.tile(prior,(len(va),1));bundle=dict(prior=prior,trees=[],medians=med)
        last=obj.loss(p);history=[];t=time.monotonic()
        for n in range(1,161):
            grad=obj.gradient(p);target=-grad/obj.w[:,None];target-=target.mean(1)[:,None]
            tree=DecisionTreeRegressor(max_depth=5,min_samples_leaf=64,max_features='sqrt',random_state=2026110508+fold*1000+n)
            tree.fit(tx,target,sample_weight=obj.w/obj.w.mean());delta=tree.predict(tx);lr=.5;accepted=False
            for attempt in range(12):
                proposed=project(p+lr*delta);loss=obj.loss(proposed)
                if loss<=last+1e-12:accepted=True;break
                lr*=.5
            if not accepted:lr=0.;proposed=p.copy();loss=last
            assert loss<=last+1e-12
            p=proposed;last=loss;pv=project(pv+lr*tree.predict(vx));bundle['trees'].append((lr,tree));history.append(dict(step=n,loss=loss,learning_rate=lr))
            if n in STEPS:
                core.GATE.check();preds[str(n)][va]=pv
                print(json.dumps(dict(name=name,fold=fold,step=n,loss=loss,seconds=round(time.monotonic()-t,1))),flush=True)
        joblib.dump(bundle,out/f'fold{fold}.joblib',compress=3);core.save(out/f'TRAINING_fold{fold}.json',history);np.savez_compressed(ck,**{str(n):preds[str(n)][va] for n in STEPS})
    results=[dict(steps=int(n),**tc.metrics(d,p)) for n,p in preds.items()];best=min(results,key=lambda a:(a['macro']['radial_G'],a['macro']['cell_MSE']))
    np.savez_compressed(out/'OOF.npz',**preds,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    core.save(out/'RESULT.json',dict(status='COMPLETE_OLD40_OOF',results=results,selected_steps=best['steps'],best_macro=best['macro'],wall_seconds=time.monotonic()-start,test_access=False));print(json.dumps(dict(name=name,selected_steps=best['steps'],best_macro=best['macro'])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='current',choices=['current','time','motion','short_time','short_motion']);ap.add_argument('--radial',type=float,default=0);a=ap.parse_args();run(a.mode,a.radial)

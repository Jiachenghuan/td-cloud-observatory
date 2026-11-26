"""Cold-core geometry inspired by CST, not a reproduction of its rain-rate algorithm."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import json, sys
import numpy as np
from scipy.ndimage import minimum_filter, convolve
from scipy.optimize import minimize
ROOT=Path.cwd();BASE=ROOT/'research/problem_research_20261029';HERE=Path(__file__).resolve().parent;OUT=HERE/'cst_geometry_v1'
sys.path.insert(0,str(BASE/'design/research_v3'));import v3_core as core

def score_scene(temp,valid,scale):
    # Match a4km analysis grid to the physical resolution discussed by Negri2002.
    valid=valid & np.isfinite(temp)
    count=valid.reshape(260,2,260,2).sum((1,3))
    t=np.where(valid,temp,0).reshape(260,2,260,2).sum((1,3))/np.maximum(count,1)
    ok=count==4;t=np.where(ok,t,400.)
    filt=np.ones((3,3));filt[1,1]=0
    neighbors=convolve(ok.astype(float),filt,mode='constant',cval=0)
    bg=convolve(np.where(ok,t,0),filt,mode='constant',cval=0)/np.maximum(neighbors,1)
    delta=bg-t
    cores=ok&(neighbors==8)&(t==minimum_filter(t,3,mode='constant',cval=400))&(t<253)&(delta>=.5)
    evidence=np.zeros((260,260),np.float32)
    for row,col in zip(*np.where(cores)):
        #0.61*(253-Tmin) original4km-pixel area motivates only the footprint scale.
        radius=np.sqrt(.61*(253-float(t[row,col]))/np.pi)*scale
        radius=max(radius,.5);half=int(np.ceil(3*radius))
        r0,r1=max(0,row-half),min(260,row+half+1);c0,c1=max(0,col-half),min(260,col+half+1)
        yy,xx=np.mgrid[r0:r1,c0:c1]
        amplitude=1/(1+np.exp((float(t[row,col])-235)/15))*(1-np.exp(-float(delta[row,col])/3))
        patch=amplitude*np.exp(-((yy-row)**2+(xx-col)**2)/(2*radius**2))
        evidence[r0:r1,c0:c1]=np.maximum(evidence[r0:r1,c0:c1],patch)
    return evidence.reshape(65,4,65,4).mean((1,3)),int(cores.sum())

def from_raw(a,v,cells):
    x=np.zeros((4225,64),np.float32);m=np.zeros((4225,64),bool)
    x[cells]=a[1];m[cells]=v
    return x.reshape(65,65,8,8).transpose(0,2,1,3).reshape(520,520),m.reshape(65,65,8,8).transpose(0,2,1,3).reshape(520,520)

def feature_bank(test=False):
    src=BASE/('execution/research_v3/independent_source_cohort_v1/sealed_reference/confirmation_bank_v1.npz' if test else 'design/research_v3/development_v1/DEVELOPMENT_40STORM_v1.npz')
    with np.load(src) as z:d={k:z[k].copy() for k in ['Y','storm','pass_id','tie','xy']+([] if test else ['fold'])}
    with np.load(BASE/'control/sprint3h_v2/DEVELOPMENT_BANK_v1.npz') as z:cells=z['grid_circle_cells'].copy()
    if test:
        with np.load(BASE/'execution/research_v3/IR_subcell_statistics_v1/confirmation_bank_v1.npz') as z:
            aa=z['IR_subcell_K_all_circle'].copy();vv=z['subcell_IR_valid'].copy();order=z['pass_order'].copy()
        it=((str(p),aa[i],vv[i]) for i,p in enumerate(order))
    else:
        ready=json.loads((BASE/'control/research_v3/microtexture_v1/READY.json').read_text())
        def items():
            for r in ready['source_files']:
                with np.load(ROOT/r['file']) as z:yield r['pass_id'],z['IR_subcell_K_all_circle'].copy(),z['subcell_IR_valid'].copy()
        it=items()
    x=np.full((len(d['Y']),3),np.nan);counts=[]
    cell=(d['xy'][:,1]//16+32)*65+d['xy'][:,0]//16+32
    for pid,a,v in it:
        t,m=from_raw(a,v,cells);ix=np.flatnonzero(d['pass_id']==pid)
        for j,scale in enumerate((.5,1.,2.)):
            score,n=score_scene(t,m,scale);x[ix,j]=score.ravel()[cell[ix]]
        counts.append(dict(pass_id=pid,core_count=n))
    assert np.isfinite(x).all();return d,x,counts

def calibrate(x,y,w):
    # Monotonic positive-slope Platt mapping; fit only in training folds.
    med=float(np.median(x));scale=max(float(np.std(x)),1e-4);z=(x-med)/scale
    w=w/w.sum()
    def fun(b):
        eta=b[0]+b[1]*z;p=1/(1+np.exp(-np.clip(eta,-60,60)))
        loss=np.sum(w*(np.logaddexp(0,eta)-y*eta))+.0001*b[1]**2
        g=np.array([np.sum(w*(p-y)),np.sum(w*(p-y)*z)+.0002*b[1]])
        return loss,g
    prior=np.clip(np.average(y,weights=w),1e-5,1-1e-5)
    opt=minimize(fun,[np.log(prior/(1-prior)),1.],jac=True,bounds=[(-30,10),(1e-6,100)],method='L-BFGS-B')
    assert opt.success,opt.message
    return dict(intercept=float(opt.x[0]),slope=float(opt.x[1]),mean=med,scale=scale)

def apply(c,x):return 1/(1+np.exp(-np.clip(c['intercept']+c['slope']*(x-c['mean'])/c['scale'],-60,60)))

def main():
    core.GATE.check();assert not OUT.exists();OUT.mkdir()
    core.save(OUT/'PLAN.json',dict(name='CST-inspired cold-core geometry, not exact CST reproduction',source='Negri,Xu,Adler2002 DOI10.1029/2000JD000265; local minima/background/area scaling',differences='AHI T13;4km averaging;minimum background deviation.5K; Gaussian instead of hard rain-area assignments; strength weighting and training-only Platt; no rain-rate or stratiform branch; original discriminant not applied',footprint_scales=[.5,1.,2.],selection='old40 OOF precision20; frozen before exposed40 evaluation',soft_labels=True,radar_mask_as_input=False))
    d,x,counts=feature_bank(False);scores={};metrics=[]
    for j,scale in enumerate((.5,1.,2.)):
        name=f'CST_GEOM_scale{scale:g}';p=np.full(len(x),np.nan)
        for fold in range(5):
            tr=np.flatnonzero(d['fold']!=fold);va=np.flatnonzero(d['fold']==fold)
            c=calibrate(x[tr,j],d['Y'][tr],core.weights(d,tr));p[va]=apply(c,x[va,j])
        scores[name]=p;metrics.append(dict(name=name,column=j,scale=scale,**core.metrics(d,p)))
    selected=min(metrics,key=lambda r:(-r['precision20'],r['Brier']))
    core.save(OUT/'SELECTION.json',dict(name=selected['name'],column=selected['column'],scale=selected['scale'],OOF=[{k:r[k] for k in ('name','precision20','Brier')} for r in metrics],test_status='already exposed40 retrospective'))
    np.savez_compressed(OUT/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    j=selected['column'];c=calibrate(x[:,j],d['Y'],core.weights(d,np.arange(len(x))))
    td,tx,tc=feature_bank(True);p=apply(c,tx[:,j]);name=selected['name']
    np.savez_compressed(OUT/'TEST_PREDICTIONS.npz',**{name:p},storm=td['storm'],pass_id=td['pass_id'],tie=td['tie'])
    core.save(OUT/'RESULT.json',dict(name=name,**core.metrics(td,p),calibrator=c,development_core_counts=counts,test_core_counts=tc,actual_calibration_fits=16,exact_paper_reproduction=False,retrospective=True))
    print(json.dumps(dict(name=name,**{k:core.metrics(td,p)[k] for k in ['precision20','Brier']})))

if __name__=='__main__':main()

"""Global-translation alignment control: same observations, fewer motion degrees of freedom."""
import build_temporal as b
import numpy as np,cv2,json
OUT=b.HERE/'translation_inputs_v1'

def one(path):
    dst=OUT/'passes'/path.name
    if dst.exists():return
    b.core.GATE.check()
    with np.load(path) as z:images=z['time'][:12,:520,:520].reshape(3,4,520,520).astype(np.float32);cells=z['cells'].copy()
    cur=images[2];extra=[];shifts=[];hann=cv2.createHanningWindow((260,260),cv2.CV_32F)
    for t,offset in enumerate([-60,-30]):
        aa=cv2.resize((310-(cur[0]*30+235))*cur[3],(260,260),interpolation=cv2.INTER_AREA)
        bb=cv2.resize((310-(images[t,0]*30+235))*images[t,3],(260,260),interpolation=cv2.INTER_AREA)
        shift,response=cv2.phaseCorrelate(aa,bb,hann);shift=np.array(shift)*2
        good=bool(response>=.05 and np.linalg.norm(shift)<=abs(offset)*2)
        if not good:shift[:]=0
        f=np.broadcast_to(shift.astype(np.float32),(520,520,2)).copy()
        aligned=np.stack([b.warp(c,f) for c in images[t]]);valid=(aligned[3]>.999)&(cur[3]>.999);aligned[:3]*=valid;aligned[3]=valid
        residual=(cur[:3]-aligned[:3])*valid;confidence=np.clip(response,0,1)*good*valid
        extra.append(np.concatenate([aligned,residual,f.transpose(2,0,1)/30*valid,confidence[None]]))
        shifts.append(dict(offset=offset,shift_pixels=shift.tolist(),phase_response=float(response),accepted=good))
    ex=b.unpack(np.concatenate(extra),cells)
    stats=np.concatenate([ex.mean(2).T,ex.std(2).T,np.quantile(ex,.1,axis=2).T,np.quantile(ex,.9,axis=2).T],axis=1).astype(np.float32)
    np.savez_compressed(dst,extra=stats,cells=cells);b.core.save(dst.with_suffix('.json'),dict(pass_id=path.stem,shifts=shifts,input_only=True))

def consolidate(test):
    tag='test' if test else 'dev'
    with np.load(b.HERE/'temporal_inputs_v1'/f'trees_{tag}.npz') as z:d={k:z[k].copy() for k in ['storm','pass_id','tie','xy']};x=z['Xtime'].copy()
    extras=np.empty((len(x),80),np.float32)
    for pid in np.unique(d['pass_id']):
        ids=np.flatnonzero(d['pass_id']==pid);flat=(d['xy'][ids,1]//16+32)*65+d['xy'][ids,0]//16+32
        with np.load(OUT/'passes'/f'{pid}.npz') as z:ix=np.searchsorted(z['cells'],flat);np.testing.assert_array_equal(z['cells'][ix],flat);extras[ids]=z['extra'][ix]
    b.core.GATE.check();np.savez_compressed(OUT/f'{tag}.npz',X=np.c_[x,extras],**d)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True);(OUT/'passes').mkdir(exist_ok=True)
    b.core.save(OUT/'PLAN.json',dict(status='FROZEN_BEFORE_MODEL_FITTING',purpose='H1 global translation vs dense flow mechanism control',source='same3times3bands',phase_resolution_km=4,window='Hann',max_shift_pixels='2*absolute_offset_minutes',minimum_response=.05,failed_shift_policy='zero shift with confidence0; no target use',tree_features=1910,model='same RF500 sqrt leaf16; development-only comparison before retrospective'))
    rng=np.random.default_rng(5);a=cv2.GaussianBlur(rng.normal(size=(260,260)).astype(np.float32),(0,0),2);past=np.roll(np.roll(a,6,axis=1),-4,axis=0)
    shift,response=cv2.phaseCorrelate(a,past,cv2.createHanningWindow((260,260),cv2.CV_32F))
    assert max(abs(np.array(shift)-[6,-4]))<.5 and response>.05
    b.core.save(OUT/'DIRECTION_AUDIT.json',dict(status='PASS',expected_4km_pixels=[6,-4],estimated=list(shift),response=response,tolerance_4km_pixels=.5,window='Hann, identical to production; unwindowed 260px padded DFT is not production method'))
    for path in sorted((b.HERE/'temporal_inputs_v1/passes').glob('*.npz')):one(path)
    consolidate(False);consolidate(True);b.core.save(OUT/'COMPLETE.json',dict(status='COMPLETE',feature_only=True))

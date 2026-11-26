"""Feature-only temporal inputs, with a tested current-to-past sampling map."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,argparse,time
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent
sys.path.insert(0,str(BASE/'design/research_v3'));import v3_core as core
sys.path.insert(0,str(BASE/'control/research_v3'));from scene_features import scene_inputs
sys.path.insert(0,str(BASE/'control/research_v4_benchmarks'));from train_scene_unet import mosaic
OUT=HERE/'temporal_inputs_v1';SOURCE=BASE/'execution/research_v5_temporal/passes'
OFFSETS=[-60,-30,0]
cv2.setNumThreads(2)

def unpack(image,cells):
    return image.reshape(-1,65,8,65,8).transpose(0,1,3,2,4).reshape(-1,4225,64)[:,cells]

def grid(shape):
    y,x=np.mgrid[:shape[0],:shape[1]];return x.astype(np.float32),y.astype(np.float32)

def flow(a,b):
    # Both are physical-window IR levels, a=current destination, b=past source.
    aa=cv2.resize(np.clip((a-180)/130,0,1)*255,(260,260),interpolation=cv2.INTER_AREA)
    bb=cv2.resize(np.clip((b-180)/130,0,1)*255,(260,260),interpolation=cv2.INTER_AREA)
    f=cv2.calcOpticalFlowFarneback(aa,bb,None,.5,4,25,5,7,1.5,cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
    return cv2.resize(f,(520,520),interpolation=cv2.INTER_LINEAR)*2

def warp(src,f):
    x,y=grid(f.shape[:2]);return cv2.remap(src,x+f[:,:,0],y+f[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)

def audit_flow():
    rng=np.random.default_rng(514);a=cv2.GaussianBlur(rng.normal(0,1,(520,520)).astype(np.float32),(0,0),3)
    a=235+a/a.std()*12;x,y=grid(a.shape)
    # Past pattern is translated +12x,-8y relative to current. Sampling map must be +12,-8.
    b=cv2.remap(a,x-12,y+8,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    f=flow(a,b);w=warp(b,f);sl=np.s_[50:-50,50:-50]
    med=np.median(f[sl].reshape(-1,2),axis=0);before=float(np.mean(abs(a[sl]-b[sl])));after=float(np.mean(abs(a[sl]-w[sl])))
    assert np.max(abs(med-[12,-8]))<1 and after<before*.15
    core.save(OUT/'FLOW_DIRECTION_AUDIT.json',dict(status='PASS',expected_current_to_past_pixels=[12,-8],median_estimated_pixels=med.tolist(),unaligned_MAE_K=before,aligned_MAE_K=after,flow_is='apparent cloud pattern displacement; not measured wind'))

def one(path):
    out=OUT/'passes'/path.name
    if out.exists():return
    core.GATE.check();start=time.monotonic()
    with np.load(path) as z:
        a=z['IR_subcell_K'];v=z['IR_valid'];cells=z['grid_circle_cells'];offset=z['time_offsets_minutes']
    assert a.shape==(3,3,3069,64);np.testing.assert_array_equal(offset,OFFSETS)
    images=np.stack([mosaic(a[t],v[t],cells)[:4,:520,:520].astype(np.float32) for t in range(3)])
    cur=images[2];xy=mosaic(a[2],v[2],cells)[4:,:520,:520].astype(np.float32)
    raw=np.concatenate([images.reshape(12,520,520),xy]);extras=[];flowstats=[]
    for t in range(2):
        current=np.where(cur[3]>0,cur[0]*30+235,310);past=np.where(images[t,3]>0,images[t,0]*30+235,310)
        f=flow(current,past);back=flow(past,current)
        aligned=np.stack([warp(c,f) for c in images[t]])
        valid=(aligned[3]>.999)&(cur[3]>.999);aligned[:3]*=valid;aligned[3]=valid
        error=np.linalg.norm(f+np.stack([warp(back[:,:,k],f) for k in range(2)],axis=-1),axis=-1)
        confidence=np.exp(-error/4)*valid
        residual=(cur[:3]-aligned[:3])*valid
        extra=np.concatenate([aligned,residual,f.transpose(2,0,1)/30*valid,confidence[None]])
        extras.append(extra);flowstats.append(dict(offset_minutes=int(offset[t]),valid_fraction=float(valid.mean()),median_displacement_pixels=float(np.median(np.linalg.norm(f[valid],axis=-1))),median_cycle_error_pixels=float(np.median(error[valid]))))
    motion=np.concatenate([raw,*extras]);assert motion.shape==(34,520,520)
    # Tree controls receive all per-frame spectral, object, texture features, signed changes,
    # and summaries of every derived aligned/change/motion/confidence channel.
    fs=[]
    for t in range(3):
        features,_,_,names=scene_inputs(a[t],v[t],cells);fs.append(features)
    xt=np.concatenate([*fs,fs[2]-fs[0],fs[2]-fs[1]],axis=1)
    ex=unpack(np.concatenate(extras),cells)
    stats=np.concatenate([ex.mean(2).T,ex.std(2).T,np.quantile(ex,.1,axis=2).T,np.quantile(ex,.9,axis=2).T],axis=1).astype(np.float32)
    xm=np.concatenate([xt,stats],axis=1)
    def pad(x):return np.pad(x,((0,0),(0,8),(0,8))).astype(np.float16)
    np.savez_compressed(out,time=pad(raw),motion=pad(motion),Xtime=xt,Xmotion=xm,cells=cells)
    core.save(out.with_suffix('.json'),dict(pass_id=path.stem,seconds=time.monotonic()-start,flow=flowstats,input_only=True,time_channels=14,motion_channels=34,tree_time_features=xt.shape[1],tree_motion_features=xm.shape[1]))
    print(json.dumps(dict(built=path.stem,seconds=round(time.monotonic()-start,2))),flush=True)

def consolidate(test,finalize=False):
    tag='test' if test else 'dev';cache=BASE/'control/research_v4_benchmarks/scene_unet_v1'/('TEST_SCENES.npz' if test else 'DEV_SCENES.npz')
    with np.load(cache) as z:pids=z['pass_id'].copy()
    paths=[OUT/'passes'/f'{p}.npz' for p in pids]
    if not all(p.exists() for p in paths) and not finalize:
        print(json.dumps(dict(split=tag,ready=sum(p.exists() for p in paths),required=len(paths))),flush=True);return
    excluded=[str(pid) for pid,p in zip(pids,paths) if not p.exists()]
    keep=np.array([p.exists() for p in paths]);pids=pids[keep];paths=[p for p in paths if p.exists()]
    assert len(paths)>0
    if finalize:
        receipt=SOURCE.parent/('RETRO40_COMPLETE.json' if test else 'OLD40_COMPLETE.json')
        source_audit=json.loads(receipt.read_text(encoding='utf-8'))
        assert set(pids)==set(source_audit['ready_pass_ids']),'Only source-audited complete common subset can be finalized'
    for mode in ['time','motion']:
        dst=OUT/f'{mode}_{tag}.npz'
        if not dst.exists():
            core.GATE.check();im=[]
            for p in paths:
                with np.load(p) as z:im.append(z[mode])
            np.savez_compressed(dst,X=np.stack(im),pass_id=pids);del im
    ref=BASE/('control/research_v3/CONFIRMATION_INPUTS_v1.npz' if test else 'design/research_v3/development_v1/DEVELOPMENT_40STORM_v1.npz')
    dst=OUT/f'trees_{tag}.npz'
    if not dst.exists():
        with np.load(ref) as z:d={k:z[k].copy() for k in ['storm','pass_id','tie','xy']}
        take=np.isin(d['pass_id'],pids);d={k:v[take] for k,v in d.items()}
        matrices={k:np.full((len(d['tie']),n),np.nan,np.float32) for k,n in [('Xtime',1830),('Xmotion',1910)]}
        for pid,path in zip(pids,paths):
            ix=np.flatnonzero(d['pass_id']==pid);flat=(d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32
            with np.load(path) as z:
                take=np.searchsorted(z['cells'],flat);np.testing.assert_array_equal(z['cells'][take],flat)
                for k in matrices:matrices[k][ix]=z[k][take]
        # Some past cells legitimately lack >=52 valid samples: tree trainers must impute on training fold only.
        np.savez_compressed(dst,**matrices,**d)
    core.save(OUT/f'COMPLETE_{tag}.json',dict(status='COMPLETE',passes=len(pids),excluded_passes=excluded,input_only=True,temporal_offsets_minutes=OFFSETS,channels=['B08','B13','B15'],motion_methods='Farneback current-to-past; shared warp for all bands; forward-back cycle confidence'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=10000);ap.add_argument('--scope',choices=['dev','test','all'],default='all');ap.add_argument('--finalize',choices=['dev','test','both']);args=ap.parse_args();OUT.mkdir(exist_ok=True);(OUT/'passes').mkdir(exist_ok=True)
    core.GATE.check();audit_flow()
    wanted=None
    if args.scope!='all':
        with np.load(BASE/'control/research_v4_benchmarks/scene_unet_v1'/('DEV_SCENES.npz' if args.scope=='dev' else 'TEST_SCENES.npz')) as z:wanted=set(z['pass_id'])
    for path in [p for p in sorted(SOURCE.glob('*.npz')) if wanted is None or p.stem in wanted][:args.limit]:one(path)
    consolidate(False,args.finalize in ['dev','both']);consolidate(True,args.finalize in ['test','both'])

if __name__=='__main__':main()

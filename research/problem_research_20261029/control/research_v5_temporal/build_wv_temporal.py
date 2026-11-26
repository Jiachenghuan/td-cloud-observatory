"""Additional measured lower-WV channel; explicit three/four-band provenance."""
import build_temporal as b
import sys,numpy as np,json,argparse
from scipy import ndimage as ndi
SOURCE=b.BASE/'execution/research_v5_short_wv';OUT=b.HERE/'wv_temporal_inputs_v1';OLD=b.HERE/'short_temporal_inputs_v1'
sys.path.insert(0,str(SOURCE));from merge_fourband import load_merged

def scalar_image(a,valid,cells):
    g=np.zeros((4225,64),np.float32);g[cells]=np.where(valid,a,0)
    return g.reshape(65,65,8,8).transpose(0,2,1,3).reshape(520,520)

def features(a,valid,cells):
    n=valid.sum(1);mean=np.divide(np.where(valid,a,0).sum(1),n,out=np.full(len(n),np.nan),where=n>=52)
    field=np.zeros(4225);field[cells]=np.nan_to_num(mean);field=field.reshape(65,65);m=np.zeros(4225);m[cells]=n>=52;m=m.reshape(65,65)
    yy,xx=np.mgrid[-32:33,-32:33];xx=xx*16;yy=yy*16;r=np.maximum(np.hypot(xx,yy),16)
    aa=np.where(valid,a,np.nan);cols=[mean,np.nanstd(aa,axis=1),np.nanmin(aa,axis=1),np.nanmax(aa,axis=1),*np.nanquantile(aa,[.1,.25,.5,.75,.9],axis=1)]
    def add(v):cols.append(v.ravel()[cells])
    for size in [3,5,9,17]:
        den=ndi.uniform_filter(m,size,mode='constant');av=ndi.uniform_filter(field,size,mode='constant')/np.maximum(den,1e-9);sq=ndi.uniform_filter(field*field,size,mode='constant')/np.maximum(den,1e-9)
        for v in [av,np.sqrt(np.maximum(sq-av*av,0)),ndi.minimum_filter(np.where(m,field,np.inf),size,mode='constant',cval=np.inf),ndi.maximum_filter(np.where(m,field,-np.inf),size,mode='constant',cval=-np.inf),field-av]:add(v)
    for sigma in [1,2,4]:
        av=ndi.gaussian_filter(field,sigma)/np.maximum(ndi.gaussian_filter(m,sigma),1e-9);dy,dx=np.gradient(av,16.,16.)
        for v in [av,np.hypot(dx,dy),(xx*dx+yy*dy)/r,ndi.laplace(av)/256]:add(v)
    for threshold in [-10,-5,0]:
        for size in [3,5,9,17]:add(ndi.uniform_filter((field>threshold)*m,size,mode='constant')/np.maximum(ndi.uniform_filter(m,size,mode='constant'),1e-9))
    pop=mean[np.isfinite(mean)];cols.extend([np.searchsorted(np.sort(pop),mean)/max(len(pop),1),mean-np.mean(pop),n/64])
    x=np.column_stack(cols).astype(np.float32);x[n<52]=np.nan;assert x.shape==(3069,56);return x

def one(path):
    dst=OUT/'passes'/path.name
    if dst.exists():return
    b.core.GATE.check();d=load_merged(path);np.testing.assert_array_equal(d['time_offsets_minutes'],[-20,-10,0]);np.testing.assert_array_equal(d['channel_order'],['B08','B10','B13','B15'])
    with np.load(OLD/'passes'/path.name) as z:oldtime=z['time'].copy();oldmotion=z['motion'].copy();xt=z['Xtime'].copy();xm=z['Xmotion'].copy();cells=z['cells'].copy()
    wvd=d['IR_subcell_K'][:,0]-d['IR_subcell_K'][:,1];valid=d['IR_valid'];images=np.stack([scalar_image(wvd[i]/20,valid[i],cells) for i in range(3)]);masks=np.stack([scalar_image(valid[i],valid[i],cells) for i in range(3)])
    xx=np.concatenate([oldtime[:12,:520,:520],images,masks,oldtime[12:14,:520,:520]]);assert xx.shape[0]==20
    extras=[]
    for i in range(2):
        start=14+i*10;flow=oldmotion[start+7:start+9,:520,:520].astype(np.float32).transpose(1,2,0)*30
        past=b.warp(images[i],flow);pm=b.warp(masks[i],flow);ok=(pm>.999)&(masks[2]>.999)&(oldmotion[start+3,:520,:520]>.999)
        extras.extend([past*ok,(images[2]-past)*ok,ok.astype(np.float32)])
    extras=np.stack(extras);mm=np.concatenate([xx,oldmotion[14:,:520,:520],extras]);assert mm.shape[0]==46
    fs=[features(wvd[i],valid[i],cells) for i in range(3)];wf=np.concatenate([*fs,fs[2]-fs[0],fs[2]-fs[1]],axis=1);assert wf.shape[1]==280
    ex=b.unpack(extras,cells);stats=np.concatenate([ex.mean(2).T,ex.std(2).T,np.quantile(ex,.1,axis=2).T,np.quantile(ex,.9,axis=2).T],axis=1)
    def pad(x):return np.pad(x,((0,0),(0,8),(0,8))).astype(np.float16)
    np.savez_compressed(dst,time=pad(xx),motion=pad(mm),Xtime=np.c_[xt,wf].astype(np.float32),Xmotion=np.c_[xm,wf,stats].astype(np.float32),cells=cells)
    b.core.save(dst.with_suffix('.json'),dict(pass_id=path.stem,features_time=2110,features_motion=2214,network_channels_time=20,network_channels_motion=46,additional_scalar='(T08-T10)/20, upper-minus-lower WV; measured B10-valid masks',same_threeband_inputs=True,valid_fraction=valid.mean((1,2)).tolist()))
    print('WV_FEATURE',path.stem,flush=True)

def consolidate(test):
    tag='test' if test else 'dev';receipt=SOURCE/('RETRO40_COMPLETE.json' if test else 'OLD40_COMPLETE.json')
    if not receipt.exists():return
    ready=json.loads(receipt.read_text(encoding='utf-8'))['ready_pass_ids']
    with np.load(b.BASE/'control/research_v4_benchmarks/scene_unet_v1'/('TEST_SCENES.npz' if test else 'DEV_SCENES.npz')) as z:allp=z['pass_id'].copy()
    pids=allp[np.isin(allp,ready)];assert set(pids)==set(ready);paths=[OUT/'passes'/f'{pid}.npz' for pid in pids]
    if not all(p.exists() for p in paths):return
    for mode,ch in [('time',20),('motion',46)]:
        dst=OUT/f'{mode}_{tag}.npz'
        if dst.exists():continue
        b.core.GATE.check();im=np.empty((len(paths),ch,528,528),np.float16)
        for i,p in enumerate(paths):
            with np.load(p) as z:im[i]=z[mode]
        np.savez_compressed(dst,X=im,pass_id=pids);del im
    dst=OUT/f'trees_{tag}.npz'
    if not dst.exists():
        ref=b.BASE/('control/research_v3/CONFIRMATION_INPUTS_v1.npz' if test else 'design/research_v3/development_v1/DEVELOPMENT_40STORM_v1.npz')
        with np.load(ref) as z:d={k:z[k].copy() for k in ['storm','pass_id','tie','xy']}
        take=np.isin(d['pass_id'],pids);d={k:v[take] for k,v in d.items()};mat={k:np.empty((len(d['tie']),n),np.float32) for k,n in [('Xtime',2110),('Xmotion',2214)]}
        for pid,p in zip(pids,paths):
            ix=np.flatnonzero(d['pass_id']==pid);flat=(d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32
            with np.load(p) as z:
                take=np.searchsorted(z['cells'],flat);np.testing.assert_array_equal(z['cells'][take],flat)
                for k in mat:mat[k][ix]=z[k][take]
        b.core.GATE.check();np.savez_compressed(dst,**mat,**d)
    b.core.save(OUT/f'COMPLETE_{tag}.json',dict(status='COMPLETE',passes=len(pids),excluded_passes=[str(p) for p in allp if p not in set(pids)],input_only=True,temporal_offsets_minutes=[-20,-10,0],channels=['B08','B10','B13','B15'],features_time=2110,features_motion=2214,network_channels_time=20,network_channels_motion=46))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scope',choices=['dev','test','all'],default='all');ap.add_argument('--limit',type=int,default=10000);a=ap.parse_args();OUT.mkdir(exist_ok=True);(OUT/'passes').mkdir(exist_ok=True)
    b.core.save(OUT/'PLAN.json',dict(status='FROZEN_BEFORE_FOURBAND_MODEL_FITS',bands=['B08','B10','B13','B15'],offsets=[-20,-10,0],WVD='upper WV T08 minus lower WV T10',new_scalar_features_per_time=56,new_tree_time_features=280,new_motion_stats=24,total_tree_features=[2110,2214],network_channels=[20,46],original_threeband_features_unchanged=True,added_band_and_mask_only=True,novelty='Known WVD representation, information ablation not a new optical-flow claim'))
    wanted=None
    if a.scope!='all':
        with np.load(b.BASE/'control/research_v4_benchmarks/scene_unet_v1'/('DEV_SCENES.npz' if a.scope=='dev' else 'TEST_SCENES.npz')) as z:wanted=set(z['pass_id'])
    paths=[p for p in sorted((SOURCE/'passes').glob('*.npz')) if p.with_suffix('.json').exists() and (wanted is None or p.stem in wanted) and (OLD/'passes'/p.name).exists()]
    for p in paths[:a.limit]:one(p)
    consolidate(False);consolidate(True)

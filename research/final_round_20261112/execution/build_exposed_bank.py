"""One shared mmap bank for all 107 exposed storms; no new-confirmation labels."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
from pathlib import Path
import sys,json,time,hashlib,shutil
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
BASE=ROOT/'research/problem_research_20261029';V6=BASE/'control/research_v6_10h';V5=V6.parent/'research_v5_temporal'
sys.path.insert(0,str(BASE/'control/sprint5h_v1/optional_environment_probe_v1/deps'));import h5py
sys.path.insert(0,str(BASE/'execution/research_v6_10h'));from c_grid import circle_cells,circle_queries,laea

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(d):
    raw=np.asarray(d[...]);a=raw.astype(float);valid=np.isfinite(a)
    for k in ['_FillValue','missing_value']:
        if k in d.attrs:valid &= raw!=np.asarray(d.attrs[k]).ravel()[0]
    if 'valid_range' in d.attrs:
        lo,hi=np.asarray(d.attrs['valid_range']).ravel()[:2];valid &= (raw>=lo)&(raw<=hi)
    a=a*float(np.asarray(d.attrs.get('scale_factor',1)).ravel()[0])+float(np.asarray(d.attrs.get('add_offset',0)).ravel()[0]);a[~valid]=np.nan;return a
def mosaic(cells,v,fill):
    a=np.full((4225,64),fill,dtype=v.dtype);a[cells]=v
    return a.reshape(65,65,8,8).transpose(0,2,1,3).reshape(520,520)
def guard():
    assert shutil.disk_usage('C:/').free>=50*2**30 and shutil.disk_usage('F:/').free>=15*2**30
    assert not (ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').exists()

def main():
    guard();out=HERE/'bank';assert out.is_dir() and out.resolve().drive.upper()=='F:'
    if (out/'READY.json').exists():print('ALREADY_READY',flush=True);return
    membership=read(V6/'expanded_v1/formal87/MEMBERSHIP.json');start=time.perf_counter()
    with np.load(V6/'profile_queries_v1/DEV.npz') as z:profile={k:z[k].copy() for k in ['classes','native_id','pass_id','storm','xy','tie']}
    with np.load(BASE/'design/research_v3/development_v1/DEVELOPMENT_40STORM_v1.npz') as z:dev={k:z[k].copy() for k in ['pass_id','Yclasses','xy','tie','storm']}
    with np.load(V6/'parallax_geometry_v1/DEV.npz') as z:gpids=z['pass_id'].astype(str);geometry=z['displacement_pixels_per_km'].copy()
    original=[dict(pass_id=str(pid),storm=str(profile['storm'][np.flatnonzero(profile['pass_id']==pid)[0]]),input_file=str(V5/'wv_temporal_inputs_v1/passes'/f'{pid}.npz'),group='original40') for pid in membership['original_development_passes']]
    records=original+[dict(r,group='exposed_additional') for r in membership['additional_training']]+[dict(r,group='historical20_now_exposed') for r in membership['external_features_only']]
    assert len(records)==177 and len({r['storm'] for r in records})==107
    oldroot=BASE/'execution/research_v3/independent_source_cohort_v1'
    reused={r['pass_id']:r for r in read(oldroot/'sealed_reference/COHORT_ROOT_READY_v1.json')['passes']}
    newroot=BASE/'execution/research_v6_10h';later={r['pass_id']:r for r in read(newroot/'READY_FINAL_STORMS.json')['rows']}
    maps={k:np.lib.format.open_memmap(out/(k+'.npy'),mode='w+',dtype=dtype,shape=shape) for k,dtype,shape in [('X',np.float16,(177,22,528,528)),('Y',np.float32,(177,4,65,65)),('M',np.float32,(177,65,65)),('NC',np.uint8,(177,520,520)),('NID',np.int32,(177,520,520))]}
    rows={k:[] for k in ['Yclasses','xy','tie','storm','pass_id','row_scene','row_cell']};audit=[]
    for i,r in enumerate(records):
        guard();pid=r['pass_id'];ip=Path(r['input_file']);actual_input_sha=sha(ip)
        if r.get('input_sha256'):assert actual_input_sha==r['input_sha256']
        with np.load(ip) as z:x=z['time'].copy();geo=z['geometry'].copy() if 'geometry' in z else None
        if r['group']=='original40':
            geo=geometry[list(gpids).index(pid)];take=profile['pass_id']==pid;xy=profile['xy'][take];cells=((xy[:,1]//16+32)*65+xy[:,0]//16+32).astype(int)
            c=mosaic(cells,profile['classes'][take],255);nid=mosaic(cells,profile['native_id'][take].astype(np.int32),-1)
            ix=dev['pass_id']==pid;rd={k:dev[k][ix] for k in ['Yclasses','xy','tie','storm','pass_id']};sources=[str(V6/'profile_queries_v1/DEV.npz')]
        else:
            if r.get('allocation')=='prior_exposed_training':
                rr=reused[pid];raw=Path(rr['raw_reference_path']);label=oldroot/rr['derived_file'];center=rr['provenance']['center_overpass_latlon']
            else:
                rr=later[pid];raw=newroot/rr['raw_reference_file'];label=newroot/rr['sealed_label_file']
                with np.load(ip) as z:center=z['center_latlon'].copy()
            with np.load(label) as z:joint=z['subcell_joint'].copy() & z['grid_eligible'][:,None]
            row_source=Path(r['target_file']) if 'target_file' in r else label
            with np.load(row_source) as z:rd={k:z[k].copy() for k in ['Yclasses','xy','tie','storm','pass_id']}
            with h5py.File(raw,'r') as f:
                g=f['radar_radiometer/KuGMI'];lat,lon,cl=[decode(g[k]) for k in ['latitude','longitude','mainprecipitationType']]
            valid=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=laea(lat[valid],lon[valid],*center)
            _,nearest=cKDTree(np.c_[rx,ry]).query(circle_queries,workers=1);native=nearest.reshape(-1,64);cat=cl[valid][nearest].reshape(-1,64)
            cq=np.full(cat.shape,255,np.uint8)
            for k,j in enumerate([0,1,2,4]):cq[joint&(cat==j)]=k
            c=mosaic(circle_cells,cq,255);nid=mosaic(circle_cells,native.astype(np.int32),-1)
            if geo is None:
                with np.load(r['target_file']) as z:geo=z['geometry'].copy()
            sources=[str(raw),str(label)]
            # Existing native cache is an independent check on exactly which queries are used.
            native_path=V6/'expanded_native_v1'/f'{pid}.npz'
            if native_path.exists():
                with np.load(native_path) as z:np.testing.assert_array_equal(c,z['NC'])
        cells=((rd['xy'][:,1]//16+32)*65+rd['xy'][:,0]//16+32).astype(int)
        y=np.zeros((4,4225),np.float32);y[:,cells]=rd['Yclasses'].T;m=np.zeros(4225,np.float32);m[cells]=1
        known=c<4;count=known.reshape(65,8,65,8).sum((1,3));reconstructed=np.stack([(c==k).reshape(65,8,65,8).sum((1,3))/np.maximum(count,1) for k in range(4)])
        np.testing.assert_allclose(reconstructed,y.reshape(4,65,65),atol=1e-6,rtol=0);np.testing.assert_array_equal(count>0,m.reshape(65,65)>0)
        ids,inv=np.unique(nid[known],return_inverse=True);lo=np.full(len(ids),255,np.uint8);hi=np.zeros_like(lo);np.minimum.at(lo,inv,c[known]);np.maximum.at(hi,inv,c[known]);np.testing.assert_array_equal(lo,hi)
        nid[~known]=-1;nid[known]=inv.astype(np.int32)
        maps['X'][i]=np.concatenate([x,np.pad(geo,((0,0),(0,8),(0,8)))],axis=0).astype(np.float16);assert np.isfinite(maps['X'][i]).all();maps['Y'][i]=y.reshape(4,65,65);maps['M'][i]=m.reshape(65,65);maps['NC'][i]=c;maps['NID'][i]=nid
        for k in rd:rows[k].append(rd[k])
        rows['row_scene'].append(np.full(len(cells),i,np.int32));rows['row_cell'].append(cells)
        audit.append(dict(index=i,pass_id=pid,storm=r['storm'],group=r['group'],input_file=str(ip),input_sha256=r.get('input_sha256') or sha(ip),source_files=sources,source_sha256=[sha(Path(p)) for p in sources],rows=len(cells),native_footprints=len(ids),known_queries=int(known.sum()),classes_and_support_reproduce_Y=True,one_class_per_native_id=True,complete_cells=int((count==64).sum()),incomplete_cells=int(((count>0)&(count<64)).sum())))
        if (i+1)%10==0:print('BANK_PASS',i+1,'seconds',round(time.perf_counter()-start,1),flush=True)
    for a in maps.values():a.flush()
    np.savez_compressed(out/'ROWS.npz',**{k:np.concatenate(v) for k,v in rows.items()})
    receipt=dict(status='COMPLETE_EXPOSED107_SHARED_BANK',storms=107,passes=177,rows=sum(r['rows'] for r in audit),records=audit,files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.glob('*.np*')},seconds=time.perf_counter()-start,new_confirmation_labels_read=False,all_historical20_exposed=True)
    (out/'READY.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print('BANK_COMPLETE',receipt['rows'],receipt['seconds'],flush=True)

if __name__=='__main__':main()

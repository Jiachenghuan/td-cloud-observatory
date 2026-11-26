"""13 raw PMW channels; fixed 16km composition support, no retrieved rain features."""
import sys,os,json,time,hashlib,subprocess
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');sys.dont_write_bytecode=True
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OLD=ROOT/'research/final_round_20261112/execution';OUT=HERE/'teacher';OUT.mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'research/problem_research_20261029/control/sprint5h_v1/optional_environment_probe_v1/deps'),str(OLD/'source')]
import numpy as np,h5py
from scipy.spatial import cKDTree
from c_grid import laea,queries,circle_cells,flatx,flaty
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(d):
 raw=np.asarray(d[...]);a=raw.astype(float);valid=np.isfinite(a)
 for k in ['_FillValue','missing_value']:
  if k in d.attrs:valid &= raw!=np.asarray(d.attrs[k]).ravel()[0]
 if 'valid_range' in d.attrs:
  lo,hi=np.asarray(d.attrs['valid_range']).ravel()[:2];valid &= (raw>=lo)&(raw<=hi)
 a=a*float(np.asarray(d.attrs.get('scale_factor',1)).ravel()[0])+float(np.asarray(d.attrs.get('add_offset',0)).ravel()[0]);a[~valid]=np.nan;return a
def match(g,lat0,lon0):
 x,y=laea(decode(g['latitude']),decode(g['longitude']),lat0,lon0);valid=np.isfinite(x)&np.isfinite(y);ids=np.flatnonzero(valid);dist,near=cKDTree(np.stack([x[valid],y[valid]],-1)).query(queries);ix=ids[near];times=np.broadcast_to(decode(g['ScanTime'])[:,None],x.shape).ravel()[ix]
 return dist,ix,times
def main():
 rawpaths=subprocess.run(['rg','--files','research/problem_research_20261029/execution','-g','*.nc'],capture_output=True,text=True,encoding='utf8',check=True).stdout.splitlines();rawindex={Path(p).stem:Path(p) for p in rawpaths}
 records=json.loads((OLD/'bank_local/READY.json').read_text())['records'];NC=np.load(OLD/'bank_local/NC.npy',mmap_mode='r');M=np.load(OLD/'bank_local/M.npy',mmap_mode='r');Y=np.load(OLD/'bank_local/Y.npy',mmap_mode='r');n=len(records)
 features=np.zeros((n,65,65,28),np.float32);targets=np.zeros((n,4,65,65),np.float32);D=np.zeros((n,65,65),bool);E=D.copy();V=D.copy();audit=[];start=time.perf_counter();inside=np.zeros(4225,bool);inside[circle_cells]=True
 for i,r in enumerate(records):
  t=time.perf_counter();raws=[Path(p) for p in r['source_files'] if p.endswith('.nc')];raw=raws[0] if raws else ROOT/'research/problem_research_20261029/execution/sprint5h_v1/B_precipitation_data_v1/raw'/(r['pass_id']+'.nc')
  if not raw.exists():raw=rawindex[r['pass_id']]
  with h5py.File(raw,'r') as f:
   meta=f['overpass_storm_metadata'];lat0=decode(meta['storm_latitude']).item();lon0=decode(meta['storm_longitude']).item();epoch=decode(f['overpass_metadata/time']).item();nominal=600*int((epoch+300)//600)
   arrays=[];gd=[];gt=[];channel_order=[]
   for group in ['S1','S2']:
    g=f['passive_microwave/'+group];channels=sorted(k for k in g if k.startswith('TB_'));dist,ix,times=match(g,lat0,lon0);tb=np.stack([decode(g[k]).ravel()[ix] for k in channels],-1);arrays.append(tb);gd.append(dist);gt.append(times);channel_order+=channels
   tb=np.concatenate(arrays,axis=1);good=np.isfinite(tb).all(1)&(gd[0]<=8)&(gd[1]<=8)&(np.abs(gt[0]-gt[1])<=180)&(np.abs(gt[0]-nominal)<=900)&(np.abs(gt[1]-nominal)<=900)
   count=good.reshape(4225,64).sum(1);safe=np.where(good[:,None],tb,0).reshape(4225,64,13);mean=safe.sum(1)/count.clip(1)[:,None];variance=np.where(good.reshape(4225,64,1),(np.nan_to_num(tb).reshape(4225,64,13)-mean[:,None])**2,0).sum(1)/count.clip(1)[:,None]
   feat=np.concatenate([mean,np.sqrt(variance),flatx[:,None]/500,flaty[:,None]/500],axis=1);valid=(count>=52)&inside;features[i]=feat.reshape(65,65,28);V[i]=valid.reshape(65,65)
   rr=f['radar_radiometer/KuGMI'];rd,ri,rt=match(rr,lat0,lon0);cl=decode(rr['mainprecipitationType']).ravel()[ri];geo=rd<=4;known=np.isin(cl,[0,1,2,4]);dt0=np.abs(gt[0]-rt);dt1=np.abs(gt[1]-rt);original=NC[i].reshape(65,8,65,8).transpose(0,2,1,3).reshape(-1);original_known=original<4;bankclasses=np.array([0,1,2,4])[original.clip(0,3)];mismatch=int(((bankclasses!=cl)&original_known).sum());assert mismatch==0,(r['pass_id'],mismatch);joint=good&geo&known&original_known&(dt0<=180)&(dt1<=180);jointn=joint.reshape(4225,64).sum(1)
   dmask=(M[i].ravel()>0)&valid&(jointn>=52);emask=valid&(geo.reshape(4225,64).sum(1)==0)
   for k,c in enumerate([0,1,2,4]):targets[i,k]=((joint&(cl==c)).reshape(4225,64).sum(1)/jointn.clip(1)).reshape(65,65)
   D[i]=dmask.reshape(65,65);E[i]=emask.reshape(65,65);delta=np.abs(targets[i]-Y[i])[:,D[i]]
   audit.append(dict(index=i,storm=r['storm'],pass_id=r['pass_id'],raw=str(raw),raw_sha256=sha(raw),channels=channel_order,original_class_mapping_mismatches=mismatch,valid_cells=int(valid.sum()),D_cells=int(dmask.sum()),extension_cells=int(emask.sum()),nominal_AHI_epoch=nominal,clock='nearest10min nominal proxy; not actual AHI pixel time',DPR_S1_abs_seconds_quantiles=np.quantile(dt0[geo&good],[0,.5,.95,1]).tolist() if (geo&good).any() else None,DPR_S2_abs_seconds_quantiles=np.quantile(dt1[geo&good],[0,.5,.95,1]).tolist() if (geo&good).any() else None,teacher_vs_original_Y_max_abs=float(delta.max()) if delta.size else None,seconds=time.perf_counter()-t))
  if i%20==0:print('FEATURES',i+1,n,audit[-1]['D_cells'],audit[-1]['extension_cells'],round(time.perf_counter()-start,1),flush=True)
 np.savez_compressed(OUT/'FEATURES.npz',features=features,teacher_target=targets,D=D,extension=E,feature_valid=V,storm=np.array([r['storm'] for r in records]),pass_id=np.array([r['pass_id'] for r in records]),class_order=np.array([0,1,2,4]))
 result=dict(status='READY',passes=n,storms=len({r['storm'] for r in records}),seconds=time.perf_counter()-start,feature_sha256=sha(OUT/'FEATURES.npz'),builder_sha256=sha(Path(__file__)),bank_sha256=sha(OLD/'bank_local/READY.json'),total_D_cells=int(D.sum()),total_extension_cells=int(E.sum()),passes_D_ge10=int((D.sum((1,2))>=10).sum()),passes_extension_ge10=int((E.sum((1,2))>=10).sum()),records=audit)
 (OUT/'FEATURE_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
if __name__=='__main__':main()

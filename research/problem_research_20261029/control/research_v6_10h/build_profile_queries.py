"""Preserve matched native-profile samples for fold-local subtype learning."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial import cKDTree
import build_profile_targets as b
HERE=b.HERE;BASE=b.BASE;t=b.t

def main():
 t.core.GATE.check();out=HERE/'profile_queries_v1';out.mkdir(exist_ok=True)
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/time_dev.npz') as z:pids=z['pass_id'].copy()
 d=t.rows(False);take=np.isin(d['pass_id'],pids);d={k:v[take] for k,v in d.items()}
 qp=np.zeros((len(d['Y']),64,7),np.float16);qc=np.full((len(d['Y']),64),255,np.uint8);qm=np.zeros(qc.shape,bool);native=np.full(qc.shape,-1,np.int32)
 roots=[(BASE/'execution/sprint5h_v1/C_spectral_data_v1','processed_v1/COHORT_COMPLETE.json'),(BASE/'execution/sprint3h_v2/independent_source_cohort_v1','sealed_reference/COHORT_ROOT_READY_v1.json')]
 registry={r['pass_id']:r for r in json.loads((BASE/'execution/sprint5h_v1/B_precipitation_data_v1/processed_v2/COHORT_COMPLETE.json').read_text(encoding='utf8'))['passes']};records=[]
 for root,file in roots:
  for row in json.loads((root/file).read_text(encoding='utf8'))['passes']:
   pid=row['pass_id']
   if pid not in set(pids):continue
   ix=np.flatnonzero(d['pass_id']==pid);raw=Path(row['raw_reference_path']) if 'raw_reference_path' in row else BASE/'execution/sprint5h_v1/B_precipitation_data_v1'/registry[pid]['raw_path']
   with b.h5py.File(raw,'r') as f:
    g=f['radar_radiometer/KuGMI'];lat=b.decode(g['latitude']);lon=b.decode(g['longitude']);cl=b.decode(g['mainprecipitationType']);h=b.decode(g['binHeight']);rate=b.decode(g['precipTotRate']);surf=b.decode(g['nearSurfPrecipTotRate'])
   geo=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=b.laea(lat[geo],lon[geo],*row['provenance']['center_overpass_latlon']);_,near=cKDTree(np.c_[rx,ry]).query(b.circle_queries,workers=1)
   with np.load(root/row['derived_file']) as z:joint=z['subcell_joint'].copy();eligible=z['grid_eligible'].copy()
   joint &= eligible[:,None];flat=(d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32;ci=np.searchsorted(b.circle_cells,flat)
   cat=cl[geo][near].reshape(-1,64);cnt=joint.sum(1);y=np.stack([np.divide(((cat==k)&joint).sum(1),cnt,out=np.zeros(len(cnt)),where=cnt>0) for k in [0,1,2,4]],1)
   np.testing.assert_allclose(y[ci],d['Yclasses'][ix],atol=1e-12,rtol=0)
   values=[np.where(np.isfinite(surf)&(surf>=0)&(surf<=300),surf,np.nan)]
   for lo,hi in b.LAYERS:
    bins=np.isfinite(h)&(h>=lo)&(h<hi);good=bins&np.isfinite(rate)&(rate>=0)&(rate<=300);n=good.sum(0);required=np.maximum(1,np.ceil(.5*bins.sum(0)))
    values.append(np.divide(np.where(good,rate,0).sum(0),n,out=np.full(n.shape,np.nan),where=n>=required))
   q=np.stack([v[geo][near].reshape(-1,64)[ci] for v in values],-1);known=joint[ci]&np.isfinite(q).all(-1)
   qp[ix]=np.log1p(np.where(np.isfinite(q),q,0))/3;qm[ix]=known;native[ix]=near.reshape(-1,64)[ci]
   for j,k in enumerate([0,1,2,4]):qc[ix]=np.where(joint[ci]&(cat[ci]==k),j,qc[ix])
   records.append(dict(pass_id=pid,valid_queries=int(known.sum()),eligible_aux_cells=int((known.sum(1)>=52).sum()),original_class_fraction_reproduced=True))
   if len(records)%10==0:print('PROFILE_QUERIES',len(records),flush=True)
 assert len(records)==len(pids)
 np.savez_compressed(out/'DEV.npz',profiles=qp,classes=qc,valid=qm,native_id=native,**{k:d[k] for k in ['storm','pass_id','tie','xy','fold']})
 (out/'RESULT.json').write_text(json.dumps(dict(status='COMPLETE',passes=len(pids),rows=len(d['Y']),valid_queries=int(qm.sum()),valid_aux_cells=int((qm.sum(1)>=52).sum()),variables=b.NAMES,transform='log1p(rate)/3',warning='Repeated nearest native radar centers are retained as area queries, never counted as independent test samples',records=records,retrospective_read=False),indent=2),encoding='utf8')
 print('PROFILE_QUERIES_COMPLETE',int(qm.sum()),flush=True)

if __name__=='__main__':main()

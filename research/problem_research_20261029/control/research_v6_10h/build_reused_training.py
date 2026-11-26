"""Reclassify already-exposed old retrospective scenes as additional training.

This is not new validation. New storm-disjoint external labels are untouched.
Original calibrated IR features are referenced in place, not duplicated.
"""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from scipy.spatial import cKDTree
import build_profile_targets as b
import build_parallax_geometry as geo
HERE=b.HERE;BASE=b.BASE;t=b.t

def main():
 assert (HERE/'EXPANDED_TRAINING_PROTOCOL.json').exists();t.core.GATE.check();out=HERE/'reused_training_v1';out.mkdir(exist_ok=True);(out/'targets').mkdir(exist_ok=True)
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/time_test.npz') as z:pids=z['pass_id'].copy()
 d=t.rows(True);keep=np.isin(d['pass_id'],pids);d={k:v[keep] for k,v in d.items()}
 root=BASE/'execution/research_v3/independent_source_cohort_v1';registry={r['pass_id']:r for r in json.loads((root/'sealed_reference/COHORT_ROOT_READY_v1.json').read_text(encoding='utf8'))['passes']};records=[]
 yy,xx=np.mgrid[:520,:520];xx=(xx-259.5)*2;yy=(yy-259.5)*2
 for pid in pids:
  target=out/'targets'/f'{pid}.npz';receipt=target.with_suffix('.json')
  if receipt.exists():records.append(json.loads(receipt.read_text(encoding='utf8')));continue
  row=registry[str(pid)];ix=np.flatnonzero(d['pass_id']==pid);flat=((d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32).astype(int)
  with np.load(root/row['derived_file']) as z:joint=z['subcell_joint'].copy();eligible=z['grid_eligible'].copy()
  joint &= eligible[:,None];ci=np.searchsorted(b.circle_cells,flat);np.testing.assert_array_equal(b.circle_cells[ci],flat)
  raw=Path(row['raw_reference_path'])
  with b.h5py.File(raw,'r') as f:
   g=f['radar_radiometer/KuGMI'];lat=b.decode(g['latitude']);lon=b.decode(g['longitude']);cl=b.decode(g['mainprecipitationType']);h=b.decode(g['binHeight']);rate=b.decode(g['precipTotRate']);surf=b.decode(g['nearSurfPrecipTotRate'])
  center=row['provenance']['center_overpass_latlon'];goodgeo=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=b.laea(lat[goodgeo],lon[goodgeo],*center);_,near=cKDTree(np.c_[rx,ry]).query(b.circle_queries,workers=1)
  cat=cl[goodgeo][near].reshape(-1,64);n=joint.sum(1);yc=np.stack([np.divide(((cat==k)&joint).sum(1),n,out=np.zeros(len(n)),where=n>0) for k in [0,1,2,4]],1);np.testing.assert_allclose(yc[ci],d['Yclasses'][ix],rtol=0,atol=1e-12)
  values=[np.where(np.isfinite(surf)&(surf>=0)&(surf<=300),surf,np.nan)]
  for lo,hi in b.LAYERS:
   bins=np.isfinite(h)&(h>=lo)&(h<hi);good=bins&np.isfinite(rate)&(rate>=0)&(rate<=300);n=good.sum(0);req=np.maximum(1,np.ceil(.5*bins.sum(0)))
   values.append(np.divide(np.where(good,rate,0).sum(0),n,out=np.full(n.shape,np.nan),where=n>=req))
  A=np.zeros((7,4225),np.float32);AM=np.zeros_like(A);Y=np.zeros((4,4225),np.float32);M=np.zeros(4225,np.float32);Y[:,flat]=d['Yclasses'][ix].T;M[flat]=1
  for k,v in enumerate(values):
   q=v[goodgeo][near].reshape(-1,64);known=joint&np.isfinite(q);n=known.sum(1);av=np.divide(np.where(known,q,0).sum(1),n,out=np.zeros(len(n)),where=n>=52)
   A[k,b.circle_cells]=np.log1p(av)/3;AM[k,b.circle_cells]=(n>=52)&eligible
  assert (AM<=M).all()
  source=BASE/'execution/research_v5_short_temporal/passes'/f'{pid}.json';sd=json.loads(source.read_text(encoding='utf8'));proj=geo.projection(sd);np.testing.assert_allclose(sd['center_latlon'],center,atol=1e-6)
  lat,lon=geo.inverse(xx,yy,*center);alat,alon=geo.apparent(lat,lon,18,proj);ax,ay=geo.laea(alat,alon,*center);field=np.stack([(ax-xx)/36,(ay-yy)/36]).astype(np.float32)
  t.core.GATE.check();np.savez_compressed(target,Y=Y.reshape(4,65,65),M=M.reshape(65,65),A=A.reshape(7,65,65),AM=AM.reshape(7,65,65),geometry=field,**{k:d[k][ix] for k in ['Yclasses','Y','storm','pass_id','tie','xy'] if k!='Y'})
  record=dict(pass_id=str(pid),storm=str(d['storm'][ix[0]]),allocation='prior_exposed_training',rows=len(ix),input_file=str(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/passes'/f'{pid}.npz'),target_file=str(target),target_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_projection=proj,original_class_targets_exact=True,new_external_labels_read=False)
  receipt.write_text(json.dumps(record,indent=2),encoding='utf8');records.append(record)
  if len(records)%10==0:print('REUSED_TRAINING_TARGETS',len(records),flush=True)
 assert len(records)==len(pids)
 (out/'READY.json').write_text(json.dumps(dict(status='COMPLETE_ADDITIONAL_TRAINING',storms=len(set(r['storm'] for r in records)),passes=len(records),rows=sum(r['rows'] for r in records),records=records,interpretation='Already exposed old retrospective data, now training-only for expanded experiments; not validation evidence',new_external_labels_read=False),indent=2),encoding='utf8');print('REUSED_TRAINING_COMPLETE',len(records),flush=True)

if __name__=='__main__':main()

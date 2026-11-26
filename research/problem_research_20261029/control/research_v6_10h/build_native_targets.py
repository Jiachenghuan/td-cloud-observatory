"""Use existing matched footprint labels without treating repeated queries as independent."""
from pathlib import Path
import json,numpy as np
import train_multiscale as base
HERE=Path(__file__).resolve().parent

def mosaic(cells,v,fill):
 out=np.full((4225,64),fill,dtype=v.dtype);out[cells]=v
 return out.reshape(65,65,8,8).transpose(0,2,1,3).reshape(520,520)

def main():
 out=HERE/'native_targets_v1';out.mkdir(exist_ok=True)
 with np.load(HERE/'profile_queries_v1/DEV.npz') as z:d={k:z[k].copy() for k in ['classes','native_id','pass_id','storm','tie','xy']}
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/time_dev.npz') as z:pids=z['pass_id'].copy()
 yy=[];ww=[];shuffled=[];shuffled_w=[];records=[];rng=np.random.default_rng(2026110613)
 for pid in pids:
  ix=np.flatnonzero(d['pass_id']==pid);c=d['classes'][ix];nid=d['native_id'][ix];known=c<4;ids,count=np.unique(nid[known],return_counts=True);weight=np.zeros_like(c,np.float32);weight[known]=1/count[np.searchsorted(ids,nid[known])]
  cells=((d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32).astype(int)
  y=mosaic(cells,c,255);w=mosaic(cells,weight,0);sc=c.copy();sw=weight.copy()
  for j in range(len(ix)):
   take=np.flatnonzero(known[j]);perm=rng.permutation(take);sc[j,take]=c[j,perm];sw[j,take]=weight[j,perm]
  for k in range(4):np.testing.assert_allclose(((c==k)*weight).sum(),((sc==k)*sw).sum(),rtol=2e-6)
  yy.append(y);ww.append(w);shuffled.append(mosaic(cells,sc,255));shuffled_w.append(mosaic(cells,sw,0))
  np.testing.assert_allclose(w.sum(),len(ids),rtol=2e-6)
  records.append(dict(pass_id=str(pid),native_footprints=len(ids),known_queries=int(known.sum()),weight_sum=float(w.sum())))
 base.old.core.GATE.check();np.savez_compressed(out/'DEV.npz',classes=np.stack(yy),weights=np.stack(ww),shuffled_classes=np.stack(shuffled),shuffled_weights=np.stack(shuffled_w),pass_id=pids)
 base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT_NATIVE_TARGETS',passes=len(pids),records=records,weighting='Within each pass, each unique matched native footprint has total loss weight1 across its repeated2km queries',spatial_null='Within each eligible16km cell, jointly permute label/weight pairs among known query locations; preserve coarse fractions, weighted class histogram, and support',interpretation='Footprint-location supervision; no independent2km observation or2km validation claim',fresh_external_labels_read=False));print('NATIVE_TARGETS_COMPLETE',sum(r['native_footprints'] for r in records),flush=True)

if __name__=='__main__':main()

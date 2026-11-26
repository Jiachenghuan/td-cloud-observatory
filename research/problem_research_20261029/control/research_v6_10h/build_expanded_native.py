"""Matched additional training footprint targets, from already-authorized labels only."""
from pathlib import Path
import argparse,json,hashlib,numpy as np
from scipy.spatial import cKDTree
import expanded_data as data
import build_profile_targets as b
from build_native_targets import mosaic
HERE=data.HERE;BASE=HERE.parent.parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);a=ap.parse_args();manifest=json.loads(Path(a.manifest).read_text());out=HERE/'expanded_native_v1';out.mkdir(exist_ok=True)
 reused_root=BASE/'execution/research_v3/independent_source_cohort_v1';reused={r['pass_id']:r for r in json.loads((reused_root/'sealed_reference/COHORT_ROOT_READY_v1.json').read_text())['passes']}
 batch=json.loads(Path(manifest['source_batch']).read_text());source=json.loads(Path(batch['source_receipt']).read_text());newroot=Path(batch['source_receipt']).parent;new={r['pass_id']:r for r in source['rows']};records=[]
 for r in manifest['additional_training']:
  pid=r['pass_id'];dest=out/f'{pid}.npz';receipt=dest.with_suffix('.json')
  if receipt.exists():records.append(json.loads(receipt.read_text()));continue
  if r['allocation']=='prior_exposed_training':
   row=reused[pid];raw=Path(row['raw_reference_path']);center=row['provenance']['center_overpass_latlon'];label=reused_root/row['derived_file']
  else:
   assert r['allocation']=='additional_development';row=new[pid];assert row['allocation']=='additional_development';raw=newroot/row['raw_reference_file'];label=newroot/row['sealed_label_file']
   with np.load(r['input_file']) as z:center=z['center_latlon'].copy()
  with np.load(label) as z:joint=z['subcell_joint'].copy();eligible=z['grid_eligible'].copy()
  joint &= eligible[:,None]
  with b.h5py.File(raw,'r') as f:
   g=f['radar_radiometer/KuGMI'];lat=b.decode(g['latitude']);lon=b.decode(g['longitude']);cl=b.decode(g['mainprecipitationType'])
  geo=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=b.laea(lat[geo],lon[geo],*center);_,near=cKDTree(np.c_[rx,ry]).query(b.circle_queries,workers=1);cat=cl[geo][near].reshape(-1,64);nid=near.reshape(-1,64);c=np.full(cat.shape,255,np.uint8)
  for k,j in enumerate([0,1,2,4]):c[joint&(cat==j)]=k
  known=c<4;ids,count=np.unique(nid[known],return_counts=True);w=np.zeros(c.shape,np.float32);w[known]=1/count[np.searchsorted(ids,nid[known])]
  n=known.sum(1);fractions=np.stack([np.divide((c==k).sum(1),n,out=np.zeros(len(n)),where=n>0) for k in range(4)])
  with np.load(r['target_file']) as z:np.testing.assert_allclose(z['Y'].reshape(4,-1)[:,b.circle_cells],fractions,rtol=0,atol=1e-6)
  nc=mosaic(b.circle_cells,c,255);nw=mosaic(b.circle_cells,w,0);np.testing.assert_allclose(nw.sum(),len(ids),rtol=2e-6)
  b.t.core.GATE.check();np.savez_compressed(dest,NC=nc,NW=nw,pass_id=np.asarray(pid));rec=dict(pass_id=pid,storm=r['storm'],native_footprints=len(ids),known_queries=int(known.sum()),target_sha256=data.sha(dest),source_target_sha256=r['target_sha256'],allocation=r['allocation'],fresh_external_labels_read=False);data.base.save(receipt,rec);records.append(rec)
  if len(records)%10==0:print('EXPANDED_NATIVE',len(records),flush=True)
 data.base.save(Path(a.manifest).parent/'NATIVE_READY.json',dict(status='COMPLETE_MATCHED_ADDITIONAL_NATIVE_TARGETS',membership_sha256=data.sha(a.manifest),records=records,fresh_external_labels_read=False));print('EXPANDED_NATIVE_COMPLETE',len(records),flush=True)

if __name__=='__main__':main()

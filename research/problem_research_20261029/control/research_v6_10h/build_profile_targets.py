"""Additional real KuGMI training supervision on exactly the existing reference support.

No new input sensor at inference. Missing profile values remain missing. Layers
are area-mean precipitation rates, not independent radar observations per 2-km
query. All matching and eligibility come from the already audited v5 pipeline.
"""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent
sys.path.insert(0,str(HERE.parent/'research_v5_temporal'))
import train_composition as t
sys.path.insert(0,str(BASE/'control/sprint5h_v1/optional_environment_probe_v1/deps'))
import h5py
sys.path.insert(0,str(BASE/'execution/research_v3/independent_source_cohort_v1'))
from c_grid import circle_cells,circle_queries,laea
from build_confirmation_bank_v1 import decode

LAYERS=[(1,3),(3,5),(5,7),(7,9),(9,12),(12,16)]
NAMES=['surface_rate']+[f'layer_{a}_{b}km_rate' for a,b in LAYERS]
OUT=HERE/'profile_targets_v1'

def main():
 t.core.GATE.check();OUT.mkdir(exist_ok=True)
 plan=dict(status='DEFINED_BEFORE_MODEL_FITS',variables=NAMES,source='existing TC PRIMED KuGMI nearSurfPrecipTotRate, precipTotRate, binHeight',height_units='km above Earth ellipsoid',rate_units='mm/hr',layers=LAYERS,transform='log1p(mean_rate_over_valid_queries)/3',validity='physical source validity; >=50% valid bins per vertical layer; >=52 known original reference query positions per coarse cell; missing stays missing',use='training auxiliary targets only; never input at validation/inference',development_only=True)
 (OUT/'PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/time_dev.npz') as z:pids=z['pass_id'].copy()
 d=t.rows(False);d={k:v[np.isin(d['pass_id'],pids)] for k,v in d.items()}
 roots=[(BASE/'execution/sprint5h_v1/C_spectral_data_v1','processed_v1/COHORT_COMPLETE.json'),(BASE/'execution/sprint3h_v2/independent_source_cohort_v1','sealed_reference/COHORT_ROOT_READY_v1.json')]
 registry={r['pass_id']:r for r in json.loads((BASE/'execution/sprint5h_v1/B_precipitation_data_v1/processed_v2/COHORT_COMPLETE.json').read_text(encoding='utf8'))['passes']}
 targets=np.zeros((len(pids),7,65,65),np.float32);valids=np.zeros_like(targets,dtype=bool);audits=[]
 occupancy=np.zeros((len(pids),21,65,65),np.float32);occupancy_valid=np.zeros_like(occupancy,dtype=bool)
 for root,file in roots:
  for row in json.loads((root/file).read_text(encoding='utf8'))['passes']:
   pid=row['pass_id']
   if pid not in set(pids):continue
   i=int(np.flatnonzero(pids==pid)[0]);raw=Path(row['raw_reference_path']) if 'raw_reference_path' in row else BASE/'execution/sprint5h_v1/B_precipitation_data_v1'/registry[pid]['raw_path']
   with h5py.File(raw,'r') as f:
    g=f['radar_radiometer/KuGMI'];lat=decode(g['latitude']);lon=decode(g['longitude']);cl=decode(g['mainprecipitationType']);height=decode(g['binHeight']);rate=decode(g['precipTotRate']);surf=decode(g['nearSurfPrecipTotRate'])
   geo=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360)
   rx,ry=laea(lat[geo],lon[geo],*row['provenance']['center_overpass_latlon'])
   _,near=cKDTree(np.c_[rx,ry]).query(circle_queries,workers=1)
   with np.load(root/row['derived_file']) as z:joint=z['subcell_joint'].copy();eligible=z['grid_eligible'].copy()
   joint &= eligible[:,None]
   ix=np.flatnonzero(d['pass_id']==pid);flat=(d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32;ci=np.searchsorted(circle_cells,flat)
   cat=cl[geo][near].reshape(-1,64);count=joint.sum(1)
   composition=np.stack([np.divide(((cat==k)&joint).sum(1),count,out=np.zeros(len(count)),where=count>0) for k in [0,1,2,4]],1)
   np.testing.assert_allclose(composition[ci],d['Yclasses'][ix],atol=1e-12,rtol=0)
   values=[np.where(np.isfinite(surf)&(surf>=0)&(surf<=300),surf,np.nan)]
   for lo,hi in LAYERS:
    bins=np.isfinite(height)&(height>=lo)&(height<hi)
    good=bins&np.isfinite(rate)&(rate>=0)&(rate<=300)
    n=good.sum(0);required=np.maximum(1,np.ceil(.5*bins.sum(0)))
    av=np.divide(np.where(good,rate,0).sum(0),n,out=np.full(n.shape,np.nan),where=n>=required)
    values.append(av)
   for k,v in enumerate(values):
    queries=v[geo][near].reshape(-1,64);known=joint&np.isfinite(queries);n=known.sum(1)
    av=np.divide(np.where(known,queries,0).sum(1),n,out=np.zeros(len(n)),where=n>=52)
    keep=(n>=52)&eligible
    targets[i,k].ravel()[circle_cells]=np.log1p(av)/3
    valids[i,k].ravel()[circle_cells]=keep
    for j,threshold in enumerate([.1,1.,5.]):
     fraction=np.divide(((queries>=threshold)&known).sum(1),n,out=np.zeros(len(n)),where=n>=52)
     occupancy[i,3*k+j].ravel()[circle_cells]=fraction
     occupancy_valid[i,3*k+j].ravel()[circle_cells]=keep
   audits.append(dict(pass_id=pid,coarse_class_targets_exact=True,valid_cells_per_target=valids[i].sum((1,2)).tolist(),source=str(raw)))
   if len(audits)%10==0:print('PROFILE_TARGETS',len(audits),flush=True)
 assert len(audits)==len(pids)
 t.core.GATE.check();np.savez_compressed(OUT/'DEV.npz',targets=targets,valid=valids,pass_id=pids,names=np.array(NAMES))
 names=NAMES+[f'{name}_fraction_ge_{threshold:g}' for name in NAMES for threshold in [.1,1.,5.]]
 np.savez_compressed(OUT/'DEV_OCCUPANCY.npz',targets=np.concatenate([targets,occupancy],1),valid=np.concatenate([valids,occupancy_valid],1),pass_id=pids,names=np.array(names))
 (OUT/'OCCUPANCY_PLAN.json').write_text(json.dumps(dict(thresholds_mm_hr=[.1,1.,5.],definition='Fraction of valid existing query locations whose layer-mean or surface rate exceeds each fixed threshold',variables=names,decision='Added before any auxiliary-supervised model fits; no retrospective targets read',missing='Same >=52 known queries; no missing-to-zero fill'),indent=2),encoding='utf8')
 (OUT/'RESULT.json').write_text(json.dumps(dict(status='COMPLETE',development_passes=len(pids),valid_cells_per_target=valids.sum((0,2,3)).tolist(),records=audits,retrospective_read=False),indent=2),encoding='utf8')
 print('PROFILE_TARGETS_COMPLETE',valids.sum((0,2,3)).tolist(),flush=True)

if __name__=='__main__':main()

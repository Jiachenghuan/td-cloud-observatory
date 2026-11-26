"""Recover already-exposed reference locations; no new radar observations or invented resolution."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,argparse
import numpy as np
from scipy.spatial import cKDTree
import train_composition as t
BASE=t.BASE;HERE=t.HERE;OUT=HERE/'subcell_reference_v1'
sys.path.insert(0,str(BASE/'control/sprint5h_v1/optional_environment_probe_v1/deps'));import h5py
sys.path.insert(0,str(BASE/'execution/research_v3/independent_source_cohort_v1'));from c_grid import circle_cells,circle_queries,laea
from build_confirmation_bank_v1 import decode

def build(test=False):
    t.core.GATE.check();OUT.mkdir(exist_ok=True);tag='test' if test else 'dev';dst=OUT/f'{tag}.npz'
    if dst.exists():return
    roots=[(BASE/'execution/research_v3/independent_source_cohort_v1','sealed_reference/COHORT_ROOT_READY_v1.json')] if test else [(BASE/'execution/sprint5h_v1/C_spectral_data_v1','processed_v1/COHORT_COMPLETE.json'),(BASE/'execution/sprint3h_v2/independent_source_cohort_v1','sealed_reference/COHORT_ROOT_READY_v1.json')]
    registry={r['pass_id']:r for r in json.loads((BASE/'execution/sprint5h_v1/B_precipitation_data_v1/processed_v2/COHORT_COMPLETE.json').read_text(encoding='utf-8'))['passes']}
    d=t.rows(test)
    with np.load(BASE/'control/research_v4_benchmarks/scene_unet_v1'/('TEST_SCENES.npz' if test else 'DEV_SCENES.npz')) as z:pids=z['pass_id'].copy()
    labels=np.full((len(pids),520,520),255,np.uint8);audits=[]
    for root,file in roots:
        for row in json.loads((root/file).read_text(encoding='utf-8'))['passes']:
            pid=row['pass_id'];i=int(np.flatnonzero(pids==pid)[0]);raw=Path(row['raw_reference_path']) if 'raw_reference_path' in row else BASE/'execution/sprint5h_v1/B_precipitation_data_v1'/registry[pid]['raw_path']
            with h5py.File(raw,'r') as f:
                g=f['radar_radiometer/KuGMI'];lat=decode(g['latitude']);lon=decode(g['longitude']);cl=decode(g['mainprecipitationType'])
            geo=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=laea(lat[geo],lon[geo],*row['provenance']['center_overpass_latlon'])
            _,near=cKDTree(np.c_[rx,ry]).query(circle_queries,workers=1);cat=cl[geo][near].reshape(-1,64)
            with np.load(root/row['derived_file']) as z:joint=z['subcell_joint'].copy();eligible=z['grid_eligible'].copy()
            joint &= eligible[:,None];assert np.isin(cat[joint],[0,1,2,4]).all()
            mapped=np.full(cat.shape,255,np.uint8)
            for j,k in enumerate([0,1,2,4]):mapped[joint&(cat==k)]=j
            ix=np.flatnonzero(d['pass_id']==pid);flat=(d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32;ci=np.searchsorted(circle_cells,flat);np.testing.assert_array_equal(circle_cells[ci],flat)
            count=joint.sum(1);yc=np.stack([np.divide((mapped==j).sum(1),count,out=np.zeros(len(count)),where=count>0) for j in range(4)],axis=1)
            np.testing.assert_allclose(yc[ci],d['Yclasses'][ix],rtol=0,atol=1e-12)
            grid=np.full((4225,64),255,np.uint8);grid[circle_cells]=mapped;labels[i]=grid.reshape(65,65,8,8).transpose(0,2,1,3).reshape(520,520)
            audits.append(dict(pass_id=pid,known_query_points=int(joint.sum()),unique_reference_centers=int(len(np.unique(near.reshape(-1,64)[joint]))),eligible_cells=int(eligible.sum()),coarse_targets_exactly_reproduced=True))
            if len(audits)%10==0:print('SUBCELL_REFERENCE',tag,len(audits),flush=True)
    t.core.GATE.check();np.savez_compressed(dst,labels=labels,pass_id=pids)
    t.core.save(OUT/f'{tag}_AUDIT.json',dict(status='PASS',passes=len(audits),class_order=[0,1,2,4],ignored_value=255,source='existing exposed KuGMI reference, unchanged nearest-center mapping and source/time/geometry mask',resolution_statement='2km query grid does not increase native radar resolution; repeated reference centers are not independent observations',records=audits))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--test',action='store_true');a=ap.parse_args();build(a.test)

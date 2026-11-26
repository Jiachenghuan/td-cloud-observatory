"""Do not execute until controller authorizes exact frozen inputs/predictions/code."""
from pathlib import Path
import argparse,json,hashlib,time,sys,os,shutil
sys.dont_write_bytecode=True
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;DESIGN=HERE.parent/'design'
sys.path[:0]=[str(ROOT/'research/problem_research_20261029/control/sprint5h_v1/optional_environment_probe_v1/deps'),str(HERE/'source')]
import numpy as np,h5py
from scipy.spatial import cKDTree
from c_grid import circle_queries,circle_cells,laea
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(d):
 raw=np.asarray(d[...]);a=raw.astype(float);valid=np.isfinite(a)
 for k in ['_FillValue','missing_value']:
  if k in d.attrs:valid &= raw!=np.asarray(d.attrs[k]).ravel()[0]
 if 'valid_range' in d.attrs:
  lo,hi=np.asarray(d.attrs['valid_range']).ravel()[:2];valid &= (raw>=lo)&(raw<=hi)
 a=a*float(np.asarray(d.attrs.get('scale_factor',1)).ravel()[0])+float(np.asarray(d.attrs.get('add_offset',0)).ravel()[0]);a[~valid]=np.nan;return a
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',required=True);args=ap.parse_args();auth_path=Path(args.authorization);auth=read(auth_path)
 # No raw reference, label archive, or reference hash is accessed before these checks.
 assert auth['reference_extraction_authorized'] is True
 assert auth['authorized_by_controller']=='01a1ced0-2b64-7093-af9e-fa992e6682ba'
 assert auth['model_selection_label_exposure_before_prediction_lock'] is False
 assert auth['acquisition_QC_label_access'] is True
 bindings={'predictions_lock_sha256':DESIGN/'CONFIRMATION_PREDICTIONS_LOCK.json','selection_sha256':DESIGN/'DEVELOPMENT_SELECTION.json','analysis_implementation_lock_sha256':DESIGN/'ANALYSIS_IMPLEMENTATION_LOCK.json','input_ready_sha256':HERE/'confirmation_inputs/READY.json','source_manifest_sha256':HERE/'source/FINAL_MANIFEST.json','source_plan_sha256':HERE/'source/PLAN.json','reference_extractor_sha256':Path(__file__),'grid_operator_sha256':HERE/'source/c_grid.py'}
 bindings.update(spatial_exploration_predictions_lock_sha256=DESIGN/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json',spatial_exploration_implementation_lock_sha256=DESIGN/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json',spatial_exploration_decision_sha256=DESIGN/'SPATIAL_EXPLORATION_DECISION.json')
 for key,path in bindings.items():assert auth[key]==sha(path),key
 companion=read(bindings['spatial_exploration_predictions_lock_sha256']);decision=read(bindings['spatial_exploration_decision_sha256']);secondary=read(bindings['spatial_exploration_implementation_lock_sha256'])
 assert companion['core_predictions_lock_sha256']==auth['predictions_lock_sha256'];assert companion['selection_sha256']==auth['selection_sha256'];assert companion['decision_sha256']==auth['spatial_exploration_decision_sha256'];assert companion['implementation_lock_sha256']==auth['spatial_exploration_implementation_lock_sha256'];assert companion['new_confirmation_labels_read'] is False
 assert companion['trigger_J']==decision['trigger_J'];assert companion['decision_status']==decision['status'];assert decision['selection_sha256']==auth['selection_sha256'];assert decision['implementation_lock_sha256']==auth['spatial_exploration_implementation_lock_sha256']
 assert secondary['code_sha256']==sha(DESIGN/'analyze_spatial_exploration.py')
 for name,digest in companion['protocol_hashes'].items():assert sha(DESIGN/name)==digest
 if decision['trigger_J']:
  assert companion['status']=='ALL_REQUIRED_J_PREDICTIONS_FROZEN';assert len(companion['predictions'])==3;assert sorted(e['seed'] for e in companion['predictions'])==[2026111201,2026111211,2026111221]
  assert all(e['config']=='J' and e['epoch']==40 for e in companion['predictions'])
 else:assert companion['status']=='NOT_TRIGGERED_FROZEN' and companion['predictions']==[]
 for entry in companion['predictions']:
  path=Path(entry['file']);assert sha(path)==entry['prediction_sha256'];assert sha(path.with_suffix('.json'))==entry['sidecar_sha256'];assert entry['input_ready_sha256']==auth['input_ready_sha256'];assert entry['new_reference_or_support_read'] is False

 predictions=read(bindings['predictions_lock_sha256']);assert predictions['status']=='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS';assert predictions['new_confirmation_labels_read'] is False
 for key in ['selection_sha256','analysis_implementation_lock_sha256','input_ready_sha256','source_manifest_sha256','source_plan_sha256']:assert predictions[key]==auth[key],key
 for entry in predictions['predictions']:
  path=Path(entry['file']);assert sha(path)==entry['prediction_sha256'];assert sha(path.with_suffix('.json'))==entry['sidecar_sha256']
 diagnostic=predictions['PMW_diagnostic']
 if diagnostic['status']=='FROZEN_BLIND_PMW_DIAGNOSTIC':
  path=Path(diagnostic['file']);assert sha(path)==diagnostic['prediction_sha256'];assert sha(path.parent/'READY.json')==diagnostic['ready_sha256'];assert sha(path.parent/'PLAN.json')==diagnostic['plan_sha256']
 inputs=read(HERE/'confirmation_inputs/READY.json');assert inputs['source_manifest_sha256']==auth['source_manifest_sha256'];assert inputs['target_labels_or_masks_read'] is False
 source=HERE/'source';manifest=read(source/'FINAL_MANIFEST.json');assert manifest['data_state']=='COMPLETE';assert [r['pass_id'] for r in manifest['rows']]==[r['pass_id'] for r in inputs['records']]
 assert shutil.disk_usage(HERE).free>=100*2**30,'C100GiB free floor'
 out=HERE/'confirmation_reference';out.mkdir(exist_ok=True)
 if (out/'READY.json').exists():
  ready=read(out/'READY.json');assert ready['authorization_sha256']==sha(auth_path);assert ready['reference_sha256']==sha(out/'REFERENCE.npz');print('REFERENCE_ALREADY_READY_AND_VERIFIED');return
 assert not (out/'REFERENCE.npz').exists(),'Partial uncommitted reference retained; explicit recovery required'
 rows={k:[] for k in ['Yclasses','storm','pass_id','tie','xy','query_classes','native_id']};audit=[]
 # Numerical extraction below follows prior frozen unseal_confirmation_reference.py.
 for record in manifest['rows']:
  pid=record['pass_id'];label=source/record['sealed_label_file'];raw=source/record['raw_reference_file'];assert label.resolve().is_relative_to(source.resolve()) and raw.resolve().is_relative_to(source.resolve())
  assert sha(label)==record['sealed_label_sha256'] and sha(raw)==record['raw_reference_sha256']
  with np.load(label,allow_pickle=False) as z:d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','tie','xy','grid_eligible','subcell_joint','center_latlon']}
  with h5py.File(raw,'r') as f:
   g=f['radar_radiometer/KuGMI'];lat,lon,cl=[decode(g[k]) for k in ['latitude','longitude','mainprecipitationType']]
  good=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=laea(lat[good],lon[good],*d['center_latlon']);_,near=cKDTree(np.c_[rx,ry]).query(circle_queries,workers=1)
  cat=cl[good][near].reshape(-1,64);joint=d['subcell_joint']&d['grid_eligible'][:,None];classes=np.full(cat.shape,255,np.uint8)
  for k,j in enumerate([0,1,2,4]):classes[joint&(cat==j)]=k
  classes=classes[d['grid_eligible']];native=near.reshape(-1,64)[d['grid_eligible']].astype(np.int32);native[classes>=4]=-1
  cells=((d['xy'][:,1]//16+32)*65+d['xy'][:,0]//16+32).astype(int);np.testing.assert_array_equal(cells,circle_cells[d['grid_eligible']]);assert (d['pass_id']==pid).all() and (d['storm']==record['storm']).all()
  count=(classes<4).sum(1);assert (count>=52).all();y=np.stack([(classes==k).sum(1)/count for k in range(4)],1);np.testing.assert_allclose(y,d['Yclasses'],atol=1e-12,rtol=0)
  known=classes<4;ids,inv=np.unique(native[known],return_inverse=True);lo=np.full(len(ids),255,np.uint8);hi=np.zeros_like(lo);np.minimum.at(lo,inv,classes[known]);np.maximum.at(hi,inv,classes[known]);np.testing.assert_array_equal(lo,hi)
  for k in ['Yclasses','storm','pass_id','tie','xy']:rows[k].append(d[k])
  rows['query_classes'].append(classes);rows['native_id'].append(native);audit.append(dict(pass_id=pid,storm=record['storm'],rows=len(cells),native_footprints=len(ids),label_sha256=sha(label),raw_reference_sha256=sha(raw),support_and_fractions_identical=True,same_native_id_one_class=True))
 arrays={k:np.concatenate(v) for k,v in rows.items()};assert len(np.unique(arrays['tie']))==len(arrays['tie']);temporary=out/'REFERENCE.working.tmp'
 with temporary.open('wb') as f:np.savez_compressed(f,**arrays,class_order=np.array([0,1,2,4]))
 os.replace(temporary,out/'REFERENCE.npz')
 receipt=dict(status='COMPLETE_AUTHORIZED_ONE_TIME_REFERENCE_UNSEAL',authorization_sha256=sha(auth_path),**{key:auth[key] for key in bindings},reference_sha256=sha(out/'REFERENCE.npz'),records=audit,rows=len(arrays['tie']),storms=len(np.unique(arrays['storm'])),passes=len(audit),new_reference_labels_read=True,unseal_unix_time=time.time(),previous_operator='research/final_round_20261112/execution/unseal_confirmation_reference.py',previous_operator_sha256=sha(ROOT/'research/final_round_20261112/execution/unseal_confirmation_reference.py'))
 (out/'READY.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8');print('AUTHORIZED_REFERENCE_READY',receipt['storms'],receipt['passes'],receipt['rows'],flush=True)
if __name__=='__main__':main()

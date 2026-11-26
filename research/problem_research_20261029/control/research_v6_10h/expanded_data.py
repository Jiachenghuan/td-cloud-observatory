"""Fixed expanded training membership; fresh confirmation inputs remain label-free."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import torch
import train_multiscale as base
HERE=Path(__file__).resolve().parent;old=base.old

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def freeze(batch,name):
 out=HERE/'expanded_v1'/name;out.mkdir(parents=True,exist_ok=True)
 reused=HERE/'reused_training_v1/READY.json';new=HERE/'additional_banks_v1'/batch
 records=json.loads(reused.read_text())['records'];fresh=json.loads(new.read_text())['records'];train=[];external=[]
 for r in records:
  q=dict(r);q['input_sha256']=sha(q['input_file']);train.append(q)
 for r in fresh:
  q=dict(r);q['input_file']=str((HERE/'additional_banks_v1'/q['input_file']).resolve())
  if q['allocation']=='additional_development':
   q['target_file']=str((HERE/'additional_banks_v1'/q['target_file']).resolve());train.append(q)
  else:
   assert not q['labels_read'] and 'target_file' not in q
   external.append(q)
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/time_dev.npz') as z:original=list(map(str,z['pass_id']))
 with np.load(HERE/'profile_targets_v1/DEV.npz') as z:np.testing.assert_array_equal(z['pass_id'],original)
 d=old.rows(False);orig_storms=set(map(str,d['storm']));add_storms={r['storm'] for r in train};ext_storms={r['storm'] for r in external}
 assert not(orig_storms&add_storms or orig_storms&ext_storms or add_storms&ext_storms)
 assert len({r['pass_id'] for r in train+external})==len(train+external)
 manifest=dict(status='FROZEN_INPUT_MEMBERSHIP',name=name,protocol_sha256=sha(HERE/'EXPANDED_TRAINING_PROTOCOL.json'),source_batch=str(new),source_batch_sha256=sha(new),reused_receipt_sha256=sha(reused),original_development_passes=original,original_development_storms=sorted(orig_storms),additional_training_storms=sorted(add_storms),external_storms=sorted(ext_storms),additional_training=train,external_features_only=external,validation='Only original 40 storms held out by original fold; added storms always training',fresh_external_labels_read=False)
 path=out/'MEMBERSHIP.json'
 if path.exists():assert json.loads(path.read_text())==manifest
 else:base.save(path,manifest)
 return path

def transform(x,kind='pool',geometry=None):
 if kind=='raw':return x.astype(np.float16)
 if kind=='raw_geometry':return np.concatenate([x,np.pad(geometry,((0,0),(0,8),(0,8)))],0).astype(np.float16)
 with torch.no_grad():
  xx=torch.tensor(x[None].astype(np.float32))
  if kind=='pool':return base.pool_inputs(xx).numpy()[0].astype(np.float16)
  if kind=='pool_geometry':return torch.cat([base.pool_inputs(xx),torch.nn.functional.avg_pool2d(torch.tensor(geometry[None]),8)],1).numpy()[0].astype(np.float16)
  import train_parallax as par
  geo=torch.tensor(geometry[None].astype(np.float32));xx=xx[:,:,:520,:520]
  if kind in ['learned','free']:return np.concatenate([x,np.pad(geometry,((0,0),(0,8),(0,8)))],0).astype(np.float16)
  if kind=='fixed10':height=torch.full((1,3,520,520),10.)
  elif kind=='lapse':height=((300-(xx[:,[0,4,8]]*30+235))/6.5).clamp(0,18)
  if kind!='none':xx=par.warp(xx,geo,height)
  return torch.cat([par.pool(xx),torch.nn.functional.avg_pool2d(geo,8)],1).numpy()[0].astype(np.float16)

def motion_control(x,mode):
 """46channels: preserve dimensions, replace alignment with Eulerian/current-only data."""
 x=x.astype(np.float32).copy()
 if mode=='wv_repeat_motion':
  for target,source in [(0,8),(1,9),(2,10),(3,11),(4,8),(5,9),(6,10),(7,11),(12,14),(13,14),(15,17),(16,17)]:x[target]=x[source]
 for t in range(2):
  ok=(x[t*4+3]>.999)&(x[11]>.999);block=20+t*10
  x[block:block+3]=x[t*4:t*4+3]*ok;x[block+3]=ok;x[block+4:block+7]=(x[8:11]-x[t*4:t*4+3])*ok
  if mode=='wv_repeat_motion':x[block+7:block+9]=0;x[block+9]=ok
  valid=(x[15+t]>.999)&(x[17]>.999)&ok;block=40+t*3;x[block]=x[12+t]*valid;x[block+1]=(x[14]-x[12+t])*valid;x[block+2]=valid
 return x.astype(np.float16)

def raw_information_control(x,mode):
 """Same20raw channels; remove history or added WVcontrast, with no new inputs."""
 x=x.copy();assert x.shape[0]==20
 if mode=='wv_current_repeat_raw':
  for target,source in [(0,8),(1,9),(2,10),(3,11),(4,8),(5,9),(6,10),(7,11),(12,14),(13,14),(15,17),(16,17)]:x[target]=x[source]
 elif mode=='wv_noextra_wv_raw':
  # Duplicate an existing normalized spectral contrast instead of the B08-B10
  # contrast; duplicate the existing three-band masks instead of its own masks.
  # Shared scene/reference eligibility is unchanged.
  for t in range(3):x[12+t]=x[4*t+1];x[15+t]=x[4*t+3]
 else:raise ValueError(mode)
 return x

def select_input(z,mode):
 if mode=='wv_motion_aligned_raw':return motion_aligned_raw(z['motion'])
 if mode in ['wv_current_repeat_raw','wv_noextra_wv_raw']:return raw_information_control(z['time'],mode)
 if mode in ['wv_eulerian_motion','wv_repeat_motion']:return motion_control(z['motion'],mode)
 _,key,channels=old.input_spec(mode);x=z[key]
 return x if channels is None else x[channels]

def motion_aligned_raw(motion):
 """Use precomputed cloud-following historical spectra in the same20raw slots."""
 assert motion.shape[0]==46
 x=motion[:20].copy()
 for t in range(2):
  block=20+10*t;wv=40+3*t
  x[4*t:4*t+3]=motion[block:block+3];x[4*t+3]=motion[block+3]
  x[12+t]=motion[wv];x[15+t]=motion[wv+2]
 return x

def load(manifest_path,mode='wv_time',kind='pool',cache=True):
 manifest_path=Path(manifest_path);manifest=json.loads(manifest_path.read_text());out=manifest_path.parent
 dest=out/f'DATA_{mode}_{kind}.npz'
 if cache and dest.exists():
  with np.load(dest) as z:
   assert str(z['membership_sha256'])==sha(manifest_path)
   return {k:z[k].copy() for k in z.files if not k.startswith('d_') and k!='membership_sha256'},{k[2:]:z[k].copy() for k in z.files if k.startswith('d_')}
 control=mode in ['wv_eulerian_motion','wv_repeat_motion'];raw_control=mode in ['wv_current_repeat_raw','wv_noextra_wv_raw'];motion_raw=mode=='wv_motion_aligned_raw';s,d=old.scenes('wv_motion' if control or motion_raw else 'wv_time' if raw_control else mode);np.testing.assert_array_equal(s['pass_id'],manifest['original_development_passes'])
 if motion_raw:s['X']=np.stack([motion_aligned_raw(x) for x in s['X']])
 if control:s['X']=np.stack([motion_control(x,mode) for x in s['X']])
 if raw_control:s['X']=np.stack([raw_information_control(x,mode) for x in s['X']])
 with np.load(HERE/'profile_targets_v1/DEV.npz') as z:s['A']=z['targets'].copy();s['AM']=z['valid'].astype(np.float32)
 geo=None
 if kind not in ['pool','raw']:
  with np.load(HERE/'parallax_geometry_v1/DEV.npz') as z:np.testing.assert_array_equal(z['pass_id'],s['pass_id']);geo=z['displacement_pixels_per_km'].copy()
 xx=[transform(x,kind,None if geo is None else geo[i]) for i,x in enumerate(s['X'])];del s['X']
 values={k:list(s[k]) for k in ['Y','M','A','AM','storm','pass_id','fold']}
 for r in manifest['additional_training']:
  assert sha(r['target_file'])==r['target_sha256'] and sha(r['input_file'])==r['input_sha256']
  with np.load(r['target_file']) as z:t={k:z[k].copy() for k in ['Y','M','A','AM']};g=z['geometry'].copy() if 'geometry' in z else None
  with np.load(r['input_file']) as z:
   if g is None and 'geometry' in z:g=z['geometry'].copy()
   xx.append(transform(select_input(z,mode),kind,g))
  for k in ['Y','M','A','AM']:values[k].append(t[k])
  values['storm'].append(r['storm']);values['pass_id'].append(r['pass_id']);values['fold'].append(-1)
 s.update({k:np.asarray(v) for k,v in values.items()});s['X']=np.stack(xx)
 assert np.isfinite(s['X']).all() and (s['AM']<=s['M'][:,None]).all()
 np.testing.assert_allclose(s['Y'].sum(1),s['M'],atol=1e-6)
 for f in range(5):assert not(set(s['storm'][s['fold']==f])&set(s['storm'][s['fold']!=f]))
 assert len(s['row_scene'])==len(d['Y']) and s['row_scene'].max()<len(manifest['original_development_passes'])
 if cache:
  old.core.GATE.check();np.savez_compressed(dest,**s,**{'d_'+k:v for k,v in d.items()},membership_sha256=np.asarray(sha(manifest_path)))
  base.save(dest.with_suffix('.json'),dict(status='COMPLETE_EXPANDED_DATA',membership_sha256=sha(manifest_path),shape=list(s['X'].shape),training_storms=len(set(s['storm'])),validation_storms=len(set(d['storm'])),additional_training_passes=int(sum(s['fold']==-1)),original_validation_rows=len(d['Y']),fresh_external_labels_read=False))
 return s,d

def external_inputs(manifest_path,mode='wv_time',kind='pool'):
 """Only loads feature banks; never opens sealed reference files."""
 manifest=json.loads(Path(manifest_path).read_text());xx=[];parts=[];row_scene=[];row_cell=[];pids=[]
 for i,r in enumerate(manifest['external_features_only']):
  assert 'target_file' not in r and not r['labels_read'];assert sha(r['input_file'])==r['input_sha256']
  with np.load(r['input_file']) as z:
   xx.append(transform(select_input(z,mode),kind,z['geometry'] if 'geometry' in z else None));part={k:z[k].copy() for k in ['storm','pass_id','tie','xy']}
  pids.append(r['pass_id']);parts.append(part);row_scene.extend([i]*len(part['tie']));xy=part['xy'];row_cell.extend(((xy[:,1]//16+32)*65+xy[:,0]//16+32).astype(int))
 d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
 return dict(X=np.stack(xx),row_scene=np.asarray(row_scene),row_cell=np.asarray(row_cell),pass_id=np.asarray(pids)),d

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);ap.add_argument('--name',required=True);ap.add_argument('--mode',default='wv_time');ap.add_argument('--kind',default='pool');a=ap.parse_args()
 path=freeze(a.batch,a.name);s,d=load(path,a.mode,a.kind);print(json.dumps(dict(status='COMPLETE',manifest=str(path),shape=list(s['X'].shape),validation_rows=len(d['Y']))),flush=True)

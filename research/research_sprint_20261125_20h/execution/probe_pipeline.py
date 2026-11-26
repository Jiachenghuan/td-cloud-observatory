"""Feasibility only: four exposed development storms; no fresh confirmation labels."""
import os, sys, json, time, hashlib, shutil
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
sys.dont_write_bytecode=True
ROOT=Path.cwd(); HERE=Path(__file__).resolve().parent
OLD=ROOT/'research/final_round_20261112/execution'; BANK=OLD/'bank_local'
sys.path[:0]=[str(ROOT/'research/problem_research_20261029/control/sprint5h_v1/optional_environment_probe_v1/deps'),str(OLD),str(OLD/'source')]
import numpy as np, h5py, torch
from scipy.spatial import cKDTree
from shared_model import SharedGprof, objective
from c_grid import laea
torch.set_num_threads(4)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(d):
 raw=np.asarray(d[...]);a=raw.astype(float);valid=np.isfinite(a)
 for k in ['_FillValue','missing_value']:
  if k in d.attrs:valid &= raw!=np.asarray(d.attrs[k]).ravel()[0]
 if 'valid_range' in d.attrs:
  lo,hi=np.asarray(d.attrs['valid_range']).ravel()[:2];valid &= (raw>=lo)&(raw<=hi)
 a=a*float(np.asarray(d.attrs.get('scale_factor',1)).ravel()[0])+float(np.asarray(d.attrs.get('add_offset',0)).ravel()[0]);a[~valid]=np.nan;return a
report={'purpose':'feasibility only; four exposed training storms; not a scientific validation result','UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'checks':{},'passes':[]}
def save():
 (HERE/'PROBE_RESULT.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
ready=json.loads((BANK/'READY.json').read_text());t=time.perf_counter()
for name,info in ready['files'].items():
 actual=sha(BANK/name);assert actual==info['sha256'];report['checks'][name]=actual
report['bank_hash_seconds']=time.perf_counter()-t
manifest=json.loads((OLD/'ADOPTED_MODEL_MANIFEST.json').read_text());(HERE/'checkpoints').mkdir(exist_ok=True)
report['restored_checkpoints']=[]
for m in manifest['models']:
 source=Path(m['checkpoint']);dest=HERE/'checkpoints'/('B0_seed%d_epoch160.pt'%m['seed'])
 if not dest.exists():shutil.copy2(source,dest)
 assert sha(dest)==m['checkpoint_sha256'];report['restored_checkpoints'].append(dict(source=str(source),destination=str(dest),sha256=m['checkpoint_sha256']))
save();print('BANK_AND_CHECKPOINTS_VERIFIED',flush=True)
records=[];seen=set()
for r in ready['records']:
 if r['storm'] not in seen:records.append(r);seen.add(r['storm'])
 if len(records)==4:break
samples=[];grids=[];start=time.perf_counter()
for r in records:
 t=time.perf_counter();raw=ROOT/'research/problem_research_20261029/execution/sprint5h_v1/B_precipitation_data_v1/raw'/(r['pass_id']+'.nc')
 with h5py.File(raw,'r') as f:
  meta=f['overpass_storm_metadata'];lat0=decode(meta['storm_latitude']).item();lon0=decode(meta['storm_longitude']).item()
  g=f['passive_microwave/S1'];channels=sorted(k for k in g if k.startswith('TB_'))
  tb=np.stack([decode(g[k]) for k in channels],-1);lat,lon=decode(g['latitude']),decode(g['longitude']);gx,gy=laea(lat,lon,lat0,lon0)
  gt=np.broadcast_to(decode(g['ScanTime'])[:,None],lat.shape);valid=np.isfinite(tb).all(-1)&np.isfinite(gx)&np.isfinite(gy)&(tb.min(-1)>30)&(tb.max(-1)<350)
  coords=np.stack([gx[valid],gy[valid]],-1);features=((tb[valid]-200)/100).astype(np.float32);times=gt[valid];tree=cKDTree(coords)
  rr=f['radar_radiometer/KuGMI'];cl=decode(rr['mainprecipitationType']);rx,ry=laea(decode(rr['latitude']),decode(rr['longitude']),lat0,lon0);rt=np.broadcast_to(decode(rr['ScanTime'])[:,None],cl.shape)
  good=np.isin(cl,[0,1,2,4])&np.isfinite(rx)&np.isfinite(ry)&(rx*rx+ry*ry<=500**2)
  dist,near=tree.query(np.stack([rx[good],ry[good]],-1));ok=(dist<=8)&(np.abs(times[near]-rt[good])<=180)
  print('MATCH_DIAGNOSTIC',np.quantile(dist,[0,.5,.95,1]).tolist(),np.quantile(np.abs(times[near]-rt[good]),[0,.5,.95,1]).tolist(),flush=True)
  target=np.searchsorted([0,1,2,4],cl[good][ok]).astype(np.int64);assert len(target)>100;samples.append((features[near[ok]],target))
  axis=np.arange(260)*4-518;xx,yy=np.meshgrid(axis,axis);dist,near=tree.query(np.stack([xx.ravel(),yy.ravel()],-1));mask=(dist<=8)&(xx.ravel()**2+yy.ravel()**2<=500**2)
  grids.append((features[near],mask.reshape(260,260)))
  s2={k:list(f['passive_microwave/S2'][k].shape) for k in f['passive_microwave/S2'] if k.startswith('TB_')}
 report['passes'].append(dict(index=r['index'],storm=r['storm'],raw=str(raw),S1_channels=channels,S2_channels=s2,valid_S1_footprints=len(features),teacher_target_footprints=len(target),fine_grid_covered=int(mask.sum()),read_map_seconds=time.perf_counter()-t));print('PASS',report['passes'][-1],flush=True)
report['four_pass_extract_seconds']=time.perf_counter()-start
torch.manual_seed(20261125);teacher=torch.nn.Sequential(torch.nn.Linear(9,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,4))
tx=torch.from_numpy(np.concatenate([s[0] for s in samples[:3]]));ty=torch.from_numpy(np.concatenate([s[1] for s in samples[:3]]));opt=torch.optim.AdamW(teacher.parameters(),lr=.003)
t=time.perf_counter()
for epoch in range(100):
 opt.zero_grad();loss=torch.nn.functional.cross_entropy(teacher(tx),ty);loss.backward();opt.step()
report['teacher']={'type':'CPU two-hidden-layer64 MLP','train_storms':3,'heldout_storms':1,'epochs':100,'train_footprints':len(tx),'seconds':time.perf_counter()-t,'train_CE':float(loss.detach()),'heldout_CE':float(torch.nn.functional.cross_entropy(teacher(torch.from_numpy(samples[3][0])),torch.from_numpy(samples[3][1])).detach()),'calibrated':False}
with torch.no_grad():pseudo=torch.stack([teacher(torch.from_numpy(g[0])).softmax(-1).reshape(260,260,4).permute(2,0,1) for g in grids[:2]]).cuda()
mask=torch.from_numpy(np.stack([g[1] for g in grids[:2]])).cuda();indices=[r['index'] for r in records[:2]]
x=torch.from_numpy(np.array(np.load(BANK/'X.npy',mmap_mode='r')[indices],dtype=np.float32)).cuda();y=torch.from_numpy(np.array(np.load(BANK/'Y.npy',mmap_mode='r')[indices])).cuda();m=torch.from_numpy(np.array(np.load(BANK/'M.npy',mmap_mode='r')[indices])).cuda()
model=SharedGprof().cuda();state=torch.load(report['restored_checkpoints'][0]['destination'],map_location='cpu',weights_only=False);model.load_state_dict(state['model']);model.train();opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
torch.cuda.reset_peak_memory_stats();steps=[]
for i in range(12):
 torch.cuda.synchronize();t=time.perf_counter();opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x,return_fine=True)
 ce=objective(z,y,m,None,None,'B0').mean();kd=(-(pseudo*z.log_softmax(1)).sum(1)*mask).sum((1,2))/mask.sum((1,2));total=ce+kd.mean();total.backward();opt.step();torch.cuda.synchronize();steps.append(time.perf_counter()-t)
report['student']={'batch_size':2,'steps':12,'same_IR_input_channels':22,'parameters':sum(p.numel() for p in model.parameters()),'seconds_per_step':steps,'median_warm_seconds':float(np.median(steps[2:])),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'last_CE':float(ce.detach()),'last_KD':float(kd.mean().detach()),'probe_checkpoint_saved':False,'pseudo_labels_in_sample_for_speed_probe_only':True}
report['student']['estimated_12_runs_40_epochs_hours']=float(np.median(steps[2:]))*89*40*12/3600
report['student']['estimated_single_40epochs_hours']=float(np.median(steps[2:]))*89*40/3600
report['C_free_bytes']=shutil.disk_usage(ROOT).free;report['F_free_bytes']=shutil.disk_usage('F:/').free;save();print(json.dumps(report['teacher']));print(json.dumps(report['student']),flush=True)

"""Matched expanded-data CV/full-fit across candidate and strong neural baselines."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch.nn import functional as F
import train_multiscale as base
import expanded_data as data
HERE=Path(__file__).resolve().parent;old=base.old

def input_kind(a):
 kind=a.kind if a.architecture=='parallax' else 'raw' if a.architecture in ['gprof','measure','native_measure','native_gprof'] else 'pool'
 return kind+'_geometry' if getattr(a,'geometry',0) and a.architecture!='parallax' else kind

def factory(a,cin):
 if a.architecture=='radial':
  from train_radial import RadialNet
  return RadialNet(cin,a.kind,a.width)
 if a.architecture.startswith('native_'):
  from train_native import NativeMeasure,NativeGprof,NativeAligned
  if getattr(a,'alignment','absent')!='absent':return NativeAligned(a.architecture.removeprefix('native_'),a.alignment,bool(a.profile),bool(getattr(a,'pointwise_control',0)))
  return (NativeMeasure if a.architecture=='native_measure' else NativeGprof)(cin,bool(a.profile))
 if a.architecture=='context':return base.ContextNet(cin,a.width,bool(a.context),bool(a.hierarchical))
 if a.architecture=='profile':
  from train_profile import ProfileNet
  return ProfileNet(cin,a.width,a.kind,7)
 if a.architecture=='parallax':
  from train_parallax import ParallaxNet
  return ParallaxNet(a.kind)
 if a.architecture=='measure':
  from train_measure import MeasureNet
  return MeasureNet(cin,a.kind,bool(a.marginal),a.width)
 from gprof_backbone import GprofComposition
 return GprofComposition(cin)

def augment(x,k,flip,a):
 if a.architecture=='parallax' or getattr(a,'geometry',0):
  from train_parallax import rotate
  raw=input_kind(a) in ['raw_geometry','learned','free'];out=rotate(x,k,flip,raw)
  if getattr(a,'flow_vectors',0):
   from flow_augmentation import components
   assert not raw
   out=components(out,k,flip)
  return F.pad(out,(0,8,0,8)) if input_kind(a)=='raw_geometry' else out
 raw=input_kind(a)=='raw';n=520 if raw else 65
 x=torch.rot90(x[:,:,:n,:n],k,(-2,-1))
 if flip:x=x.flip(-1)
 return F.pad(x,(0,8,0,8)) if raw else x

def predict(net,s,ids,a,tta=False,xgpu=None):
 net.eval();pp=[];batch=2 if input_kind(a) in ['raw','raw_geometry','learned','free'] else 8
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  for j in range(0,len(ids),batch):
   ix=ids[j:j+batch];x=xgpu[ix].float() if xgpu is not None else torch.tensor(s['X'][ix].astype(np.float32),device='cuda');out=[]
   for k,flip in ([(k,f) for k in range(4) for f in [False,True]] if tta else [(0,False)]):
    p=net(augment(x,k,flip,a) if tta else x)
    if flip:p=p.flip(-1)
    if k:p=torch.rot90(p,-k,(-2,-1))
    out.append(p.float())
   pp.append(torch.stack(out).mean(0).cpu().numpy())
 return np.concatenate(pp)

def fit(s,tr,a,epochs,seed,callback):
 if a.architecture=='radial':
  from train_radial import train
  return train(s,tr,a,epochs,seed,callback)
 if a.architecture.startswith('native_'):
  import train_native as p
  a.backbone=a.architecture.removeprefix('native_')
  return p.train(s,tr,a,epochs,seed,callback)
 if a.architecture=='context':return base.train(s,tr,a,epochs,seed,callback)
 if a.architecture=='profile':
  import train_profile as p
  return p.train(s,tr,a,epochs,seed,callback)
 if a.architecture=='parallax':
  import train_parallax as p
  return p.train(s,tr,a,epochs,seed,callback)
 import train_gprof as p
 if a.architecture=='measure':p.GprofComposition=lambda cin:factory(a,cin)
 if getattr(a,'geometry',0):
  def batch(ss,ids,rng=None):
   x=ss['_Xgpu'][ids].float() if '_Xgpu' in ss else torch.tensor(ss['X'][ids].astype(np.float32),device='cuda');y=torch.tensor(ss['Y'][ids],device='cuda');m=torch.tensor(ss['M'][ids],device='cuda')
   if rng is not None:
    k=int(rng.integers(4));flip=bool(rng.integers(2));x=augment(x,k,flip,a);y,m=[torch.rot90(v,k,(-2,-1)) for v in [y,m]]
    if flip:y,m=[v.flip(-1) for v in [y,m]]
   return x,y,m
  p.old.batch=batch
 return p.train(s,tr,a,epochs,seed,callback)

def load(a):
 s,d=data.load(a.manifest,a.mode,input_kind(a))
 if a.architecture.startswith('native_'):
  assert a.mode in ['wv_time','wv_current_repeat_raw','wv_noextra_wv_raw','wv_motion_aligned_raw']
  ready=json.loads((Path(a.manifest).parent/'NATIVE_READY.json').read_text());assert ready['membership_sha256']==data.sha(a.manifest)
  with np.load(HERE/'native_targets_v1/DEV.npz') as z:nc=list(z['classes']);nw=list(z['weights']);original=list(map(str,z['pass_id']))
  np.testing.assert_array_equal(s['pass_id'][:len(original)],original)
  records={r['pass_id']:r for r in ready['records']}
  for pid in s['pass_id'][len(original):]:
   path=HERE/'expanded_native_v1'/f'{pid}.npz';assert data.sha(path)==records[str(pid)]['target_sha256']
   with np.load(path) as z:nc.append(z['NC'].copy());nw.append(z['NW'].copy())
  s['NC']=np.stack(nc);s['NW']=np.stack(nw)
 if a.architecture=='profile':
  if a.target_set=='surface_repeat':s['A']=np.repeat(s['A'][:,:1],7,axis=1)
  elif a.target_set=='vertical_only':s['AM'][:,0]=0
 return s,d

def selection_keys(a):return [str(ep)+('_tta' if t else '') for ep in a.checkpoints for t in ([False,True] if a.tta else [False])]

def run_cv(a,out):
 s,d=load(a);scores={key:np.full((len(d['Y']),4),np.nan,np.float32) for key in selection_keys(a)};start=time.monotonic()
 for fold in range(5):
  tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fp=out/f'OOF_fold{fold}.npz'
  if fp.exists():
   with np.load(fp) as z:
    np.testing.assert_array_equal(z['tie'],d['tie'][take])
    for key in scores:scores[key][take]=z[key]
   continue
  def cb(net,ep,*args):
   xgpu=args[0] if args else s.get('_Xgpu')
   for tta in ([False,True] if a.tta else [False]):
    key=str(ep)+('_tta' if tta else '');p=old.to_rows(s,va,predict(net,s,va,a,tta,xgpu));scores[key][take]=p[take]
   torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold,input_channels=s['X'].shape[1],membership_sha256=data.sha(a.manifest)),out/f'epoch{ep}_fold{fold}.pt')
  net=fit(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache()
  np.savez_compressed(fp,**{key:p[take] for key,p in scores.items()},tie=d['tie'][take]);print('EXPANDED_FOLD_COMPLETE',out.name,fold,flush=True)
 results=[dict(key=key,epoch=int(key.split('_')[0]),tta=key.endswith('_tta'),**old.metrics(d,p)) for key,p in scores.items()]
 best=min(results,key=lambda x:(x['macro']['radial_G'],x['macro']['cell_MSE']))
 np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
 base.save(out/'RESULT.json',dict(status='COMPLETE_EXPANDED_DEVELOPMENT',selected_key=best['key'],selected_epoch=best['epoch'],selected_tta=best['tta'],best_macro=best['macro'],results=results,training_storms=len(set(s['storm'])),validation_storms=len(set(d['storm'])),parameters=sum(p.numel() for p in factory(a,s['X'].shape[1]).parameters()),wall_seconds=time.monotonic()-start,fresh_external_labels_read=False))
 print(json.dumps(dict(model=out.name,best_key=best['key'],macro=best['macro'])),flush=True)

def run_final(a,out):
 lock=HERE/'CONFIRMATION_LOCK.json';assert lock.exists(),'Freeze candidate, baseline, data and analysis before final prediction.'
 spec=json.loads(lock.read_text());assert str(out.resolve()) in spec['neural_models']
 assert data.sha(a.manifest)==spec['training_membership_sha256'];result=json.loads((out/'RESULT.json').read_text());ep=result['selected_epoch'];s,d=load(a);target=out/'FINAL_MODEL.pt'
 if target.exists():
  q=torch.load(target,weights_only=False,map_location='cpu');assert q['membership_sha256']==data.sha(a.manifest) and q['epoch']==ep;net=factory(a,s['X'].shape[1]).cuda();net.load_state_dict(q['model'])
 else:
  def cb(net,e,*_):
   if e==ep:torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,input_channels=s['X'].shape[1],membership_sha256=data.sha(a.manifest)),target)
  net=fit(s,np.arange(len(s['X'])),a,ep,a.seed+100,cb)
 del s,d;torch.cuda.empty_cache();external_manifest=Path(spec.get('prediction_membership',a.manifest))
 features,meta=data.external_inputs(external_manifest,a.mode,input_kind(a));pred=old.to_rows(features,np.arange(len(features['X'])),predict(net,features,np.arange(len(features['X'])),a,result['selected_tta']))
 assert np.isfinite(pred).all();np.testing.assert_allclose(pred.sum(1),1,atol=2e-6)
 np.savez_compressed(out/'FRESH_EXTERNAL_PREDICTIONS.npz',pred=pred,**meta)
 base.save(out/'FINAL_PREDICTION_RECEIPT.json',dict(status='COMPLETE_PREDICTIONS_WITHOUT_LABELS',model_sha256=data.sha(target),prediction_sha256=data.sha(out/'FRESH_EXTERNAL_PREDICTIONS.npz'),lock_sha256=data.sha(lock),training_membership_sha256=data.sha(a.manifest),prediction_membership_sha256=data.sha(external_manifest),selected_epoch=ep,tta=result['selected_tta'],rows=len(pred),storms=len(set(meta['storm'])),fresh_external_labels_read=False))
 print('FRESH_EXTERNAL_PREDICTIONS_COMPLETE',out.name,len(pred),flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--name',required=True);ap.add_argument('--architecture',choices=['context','profile','gprof','measure','parallax','native_measure','native_gprof','radial'],required=True);ap.add_argument('--mode',default='wv_time');ap.add_argument('--kind',default='aux');ap.add_argument('--geometry',type=int,default=0);ap.add_argument('--alignment',choices=['absent','none','fixed10','learned','free','reversed'],default='absent');ap.add_argument('--loss',default='ce');ap.add_argument('--width',type=int,default=64);ap.add_argument('--context',type=int,default=1);ap.add_argument('--hierarchical',type=int,default=0);ap.add_argument('--aux-weight',type=float,default=1);ap.add_argument('--target-set',default='standard');ap.add_argument('--shuffle',type=int,default=0);ap.add_argument('--marginal',type=int,default=0);ap.add_argument('--native-weight',type=float,default=1);ap.add_argument('--profile',type=int,default=0);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--seed',type=int,default=base.SEED);ap.add_argument('--tta',type=int,default=1);ap.add_argument('--stage',choices=['cv','final'],default='cv');ap.add_argument('--lr',type=float,default=.001);ap.add_argument('--radial-weight',type=float,default=1);ap.add_argument('--flow-vectors',type=int,default=0);ap.add_argument('--pointwise-control',type=int,default=0);ap.add_argument('--stable-mixture-ce',type=int,default=0);a=ap.parse_args();a.naux=7;a.manifest=str(Path(a.manifest).resolve())
 assert a.mode.startswith('wv_');assert a.architecture!='parallax' or a.mode=='wv_time'
 if a.alignment!='absent':assert a.architecture.startswith('native_') and a.geometry==1
 out=Path(a.manifest).parent/'models'/a.name;out.mkdir(parents=True,exist_ok=True)
 plan=dict(args={k:v for k,v in vars(a).items() if k!='stage'},membership_sha256=data.sha(a.manifest),validation='Original 40-storm held-out folds; additional storms training only',fresh_external_labels_read=False)
 if (out/'PLAN.json').exists():
  previous=json.loads((out/'PLAN.json').read_text());previous['args'].setdefault('flow_vectors',0);previous['args'].setdefault('pointwise_control',0);previous['args'].setdefault('stable_mixture_ce',0);assert previous==plan
 else:base.save(out/'PLAN.json',plan)
 dependency_file=HERE/'GPU_JOB_DEPENDENCIES.json'
 if a.stage=='cv' and dependency_file.exists():
  dependency=json.loads(dependency_file.read_text()).get('dependencies',{}).get(a.name)
  if dependency:
   while not (HERE/dependency).exists():time.sleep(15)
 (run_cv if a.stage=='cv' else run_final)(a,out)

if __name__=='__main__':main()

"""Five storm-cross-fitted CPU teachers with independent storm calibration."""
import os,sys,time,json,hashlib,math
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');sys.dont_write_bytecode=True
import numpy as np,torch
from scipy.optimize import minimize_scalar
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;SOURCE=HERE/'teacher';OUT=HERE/'teacher_geometry_probe';OUT.mkdir(exist_ok=True);OLD=ROOT/'research/final_round_20261112/execution';torch.set_num_threads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
def weighted_rows(indices,D,storms):
 ids=[];cells=[];weights=[];present=[i for i in indices if D[i].sum()>0];counts={s:sum(storms[i]==s for i in present) for s in {storms[i] for i in present}}
 for i in present:
  cs=np.flatnonzero(D[i].ravel());ids.extend([i]*len(cs));cells.extend(cs);weights.extend([1/(counts[storms[i]]*len(cs)*len(counts))]*len(cs))
 return np.array(ids),np.array(cells),np.array(weights,np.float32)
def main():
 start=time.perf_counter();cpu_start=time.process_time();protocol=json.loads((OUT/'PROTOCOL.json').read_text());assert protocol['code_sha256']==sha(Path(__file__));contract=HERE.parent/'design/IMPLEMENTATION_CONTRACT.json';audit=json.loads((SOURCE/'FEATURE_AUDIT.json').read_text());assert audit['feature_sha256']==sha(SOURCE/'FEATURES.npz')
 featurelock=json.loads((SOURCE/'FEATURE_LOCK.json').read_text());assert featurelock['S2_center_tolerance_km']==8;assert featurelock['feature_sha256']==sha(SOURCE/'FEATURES.npz');assert featurelock['builder_sha256']==sha(HERE/'build_teacher_features.py')
 with np.load(SOURCE/'FEATURES.npz') as z:data={k:z[k].copy() for k in z.files}
 features=data['features'][...,protocol['feature_columns']].reshape(len(data['storm']),4225,2);targets=data['teacher_target'].transpose(0,2,3,1).reshape(len(features),4225,4);D=data['D'];storms=data['storm'];folds=json.loads((OLD/'FOLDS.json').read_text())['storm_to_fold'];scene_fold=np.array([folds[s] for s in storms]);prob=np.full_like(data['teacher_target'],.25);rawprob=prob.copy();models=[]
 lock=dict(status='FROZEN_DESCRIPTIVE_GEOMETRY_PROBE',protocol_sha256=sha(OUT/'PROTOCOL.json'),contract_sha256=sha(contract),feature_sha256=sha(SOURCE/'FEATURES.npz'),supplement_sha256=sha(HERE.parent/'design/CORE_SUPPLEMENT_V2.json'),feature_lock_sha256=sha(SOURCE/'FEATURE_LOCK.json'),teacher_code_sha256=sha(Path(__file__)),feature_code_sha256=sha(HERE/'build_teacher_features.py'),folds_sha256=sha(OLD/'FOLDS.json'),epochs=200,batch=4096,seed=2026112501)
 assert not (OUT/'TEACHER_TRAINING_LOCK_v2.json').exists();save(OUT/'TEACHER_TRAINING_LOCK_v2.json',lock)
 for fold in range(5):
  t=time.perf_counter();held=sorted(set(storms[scene_fold==fold]));outer=sorted(set(storms)-set(held),key=lambda s:hashlib.sha256(f'2026112501|outer{fold}|{s}'.encode()).hexdigest());cal=outer[:math.ceil(.2*len(outer))];fit=outer[len(cal):];assert not set(fit)&set(cal) and not set(held)&(set(fit)|set(cal))
  fi,fc,fw=weighted_rows(np.flatnonzero(np.isin(storms,fit)),D,storms);ci,cc,cw=weighted_rows(np.flatnonzero(np.isin(storms,cal)),D,storms);assert len(fi)>100 and len(ci)>100
  xx=features[fi,fc].astype(np.float64);mean=np.average(xx,axis=0,weights=fw);std=np.sqrt(np.average((xx-mean)**2,axis=0,weights=fw)).clip(1e-6);tx=torch.from_numpy(((xx-mean)/std).astype(np.float32));ty=torch.from_numpy(targets[fi,fc]);tw=torch.from_numpy(fw*len(fw));cx=torch.from_numpy(((features[ci,cc]-mean)/std).astype(np.float32));cy=torch.from_numpy(targets[ci,cc]);cw_t=torch.from_numpy(cw)
  torch.manual_seed(2026112501+fold);rng=np.random.default_rng(2026112501+fold);net=torch.nn.Sequential(torch.nn.Linear(2,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,4));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);trace=[]
  for ep in range(200):
   assert time.perf_counter()-start<300 and time.process_time()-cpu_start<300,'Geometry CPU probe 5minute cap'
   order=rng.permutation(len(tx));acc=0
   for j in range(0,len(tx),4096):
    ids=order[j:j+4096];opt.zero_grad(set_to_none=True);loss=(-(ty[ids]*net(tx[ids]).log_softmax(1)).sum(1)*tw[ids]).mean();assert torch.isfinite(loss);loss.backward();opt.step();acc+=float(loss.detach())*len(ids)/len(tx)
   if ep%25==0:trace.append({'epoch':ep+1,'loss':acc});print('TEACHER',fold,ep+1,round(acc,5),round(time.perf_counter()-t,1),flush=True)
  net.eval()
  with torch.no_grad():calibration_logits=net(cx)
  def objective(T):return float((-(cy*(calibration_logits/float(T)).log_softmax(1)).sum(1)*cw_t).sum())
  solution=minimize_scalar(objective,bounds=(.5,5),method='bounded',options={'xatol':1e-5});T=float(solution.x);assert solution.success
  with torch.no_grad():
   for i in np.flatnonzero(scene_fold==fold):
    logits=net(torch.from_numpy(((features[i]-mean)/std).astype(np.float32)));p=(logits/T).softmax(1).numpy().T.reshape(4,65,65);rp=logits.softmax(1).numpy().T.reshape(4,65,65);p[:,~data['feature_valid'][i]]=.25;rp[:,~data['feature_valid'][i]]=.25;prob[i]=p;rawprob[i]=rp
  record=dict(fold=fold,fit_storms=fit,calibration_storms=cal,heldout_storms=held,fit_cells=len(fi),calibration_cells=len(ci),mean=mean.tolist(),std=std.tolist(),temperature=T,calibration_softCE_before=objective(1),calibration_softCE_after=objective(T),seconds=time.perf_counter()-t,trace=trace,target_storm_excluded_from_fit_and_calibration=True)
  torch.save(dict(model=net.state_dict(),mean=mean,std=std,temperature=T,fold=fold),OUT/f'TEACHER_fold{fold}.pt');record['checkpoint_sha256']=sha(OUT/f'TEACHER_fold{fold}.pt');save(OUT/f'TEACHER_fold{fold}.json',record);models.append(record)
 np.savez_compressed(OUT/'PSEUDO.npz',prob=prob,uncalibrated_prob=rawprob,D=D,extension=data['extension'],feature_valid=data['feature_valid'],teacher_target=data['teacher_target'],storm=storms,pass_id=data['pass_id'],class_order=data['class_order'])
 (OUT/'passes').mkdir(exist_ok=True)
 for i,pid in enumerate(data['pass_id']):np.savez_compressed(OUT/'passes'/(pid+'.npz'),q_teacher=prob[i],mask_dpr=D[i],mask_ext=data['extension'][i],feature_valid=data['feature_valid'][i],teacher_target=data['teacher_target'][i],pass_id=pid,storm=storms[i],class_order=data['class_order'],fold=scene_fold[i])
 result=dict(status='READY_GEOMETRY_ONLY_DESCRIPTIVE',CPU_seconds=time.process_time()-cpu_start,protocol_sha256=sha(OUT/'PROTOCOL.json'),supplement_sha256=sha(HERE.parent/'design/CORE_SUPPLEMENT_V2.json'),file_sha256=sha(OUT/'PSEUDO.npz'),training_lock_sha256=sha(OUT/'TEACHER_TRAINING_LOCK_v2.json'),seconds=time.perf_counter()-start,models=models,new_confirmation_labels_read=False,old20_development_used=False)
 save(OUT/'PSEUDO_LOCK.json',result)
 sys.path.insert(0,str(HERE.parent/'design'))
 from evaluation_core import evaluate,canonical_probability
 with np.load(SOURCE/'PSEUDO.npz') as base:baseprob=base['prob'].copy()
 idx=np.nonzero(D);scene=idx[0];flat=idx[1]*65+idx[2];grid=np.arange(-32,33)*16;xx,yy=np.meshgrid(grid,grid);xy=np.stack([xx,yy],-1)
 d=dict(Yclasses=canonical_probability(np.moveaxis(data['teacher_target'],1,-1)[D]),storm=storms[scene],pass_id=data['pass_id'][scene],tie=np.array([f'{data["pass_id"][i]}::{c}' for i,c in zip(scene,flat)]),xy=xy[idx[1],idx[2]])
 evaluations={name:evaluate(d,np.moveaxis(q,1,-1)[D],perpass=True) for name,q in [('geometry_calibrated',prob),('formal13_calibrated',baseprob)]}
 for m in models:
  b=json.loads((SOURCE/f'TEACHER_fold{m["fold"]}.json').read_text())
  for key in ['fit_storms','calibration_storms','heldout_storms']:assert m[key]==b[key]
 assert sha(SOURCE/'PSEUDO.npz')==protocol['formal_pseudo_sha256']
 diagnostic=dict(parameter_count=4612,formal13_parameter_count=6276,status='COMPLETE_DESCRIPTIVE_GEOMETRY_INPUT_ABLATION',protocol_sha256=sha(OUT/'PROTOCOL.json'),source_feature_sha256=sha(SOURCE/'FEATURES.npz'),source_pseudo_sha256=sha(SOURCE/'PSEUDO.npz'),pseudo_sha256=sha(OUT/'PSEUDO.npz'),evaluations=evaluations,seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu_start,same_D_support_target_and_partitions=True,additional_coverage_tested=False,formal_teacher_replaced=False,student_or_selection_trigger=False,scope='Fixed xy-only MLP diagnostic on the identical13TB-defined common support. Same hidden layers but fewer first-layer parameters. Not an optimal radial-prior bound or pure modality causal effect; no extension truth. Previously reused107 training storms, descriptive only; no p-values, no architecture selection, no spatial-J trigger impact.',new_confirmation_labels_read=False,old20_development_used=False)
 save(OUT/'RESULT.json',diagnostic);print(json.dumps({k:v['macro'] for k,v in evaluations.items()}),flush=True)

if __name__=='__main__':main()

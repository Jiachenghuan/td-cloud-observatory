"""One GPU queue: matched 40-epoch continuation of the three frozen B0 students."""
import os,sys,time,json,hashlib,shutil,argparse,math
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');sys.dont_write_bytecode=True
import numpy as np,torch
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OLD=ROOT/'research/final_round_20261112/execution';BANK=OLD/'bank_local'
sys.path.insert(0,str(OLD))
from shared_model import SharedGprof,objective,rotate_geometry
from gprof_backbone import log_mean_probabilities
torch.set_num_threads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def guard():
 assert shutil.disk_usage(ROOT).free>=100*2**30,'C100GiB free floor'
 assert time.time()<1795662215,'Final3h reporting reserve reached'
 budget=read(HERE/'J_ALLOCATION_BUDGET.json');assert time.time()-budget['start_unix_time']<3540,'J allocation budget reached'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',choices=['J'],required=True);ap.add_argument('--seed',type=int,required=True);args=ap.parse_args();guard()
 lock=read(HERE/'STUDENT_LOCK_J.json');assert lock['trainer_sha256']==sha(Path(__file__));decision=read(HERE.parent/'design/SPATIAL_EXPLORATION_DECISION.json');assert decision['trigger_J'] is True;assert sha(HERE.parent/'design/SPATIAL_EXPLORATION_DECISION.json')==lock['decision_sha256']
 for name,h in lock['bank_hashes'].items():assert sha(BANK/name)==h
 seed=args.seed;config=args.config;assert seed in lock['seeds'];out=HERE/'models'/config/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
 assert not (out/'RESULT.json').exists(),'Completed fit immutable'
 a={k:np.load(BANK/(k+'.npy'),mmap_mode='r') for k in ['X','Y','M']};records=read(BANK/'READY.json')['records'];n=len(records)
 if config!='C':
  tl=read(HERE/'teacher_spatial_probe/PSEUDO_LOCK.json');assert tl['status']=='READY_CROSSFITTED_SPATIAL_RESIDUAL';assert tl['protocol_sha256']==lock['spatial_protocol_sha256'];assert tl['file_sha256']==sha(HERE/'teacher_spatial_probe/PSEUDO.npz')
  with np.load(HERE/'teacher_spatial_probe/PSEUDO.npz') as z:kd={k:z[k].copy() for k in ['prob','D','extension']}
 else:tl=None
 if config=='I':
  assert sha(HERE/'teacher_ir/OOF_PROB.npz')==lock['IR_teacher_probability_sha256']
  with np.load(HERE/'teacher_ir/OOF_PROB.npz') as z:kd['prob']=z['prob'].copy()
  assert kd['prob'].shape==(n,4,65,65)
 start=HERE/'checkpoints'/f'B0_seed{seed}_epoch160.pt';assert sha(start)==lock['initial_checkpoints'][str(seed)]
 rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 net=SharedGprof().cuda();net.load_state_dict(torch.load(start,map_location='cpu',weights_only=False)['model']);opt=torch.optim.AdamW(net.parameters(),lr=lock['lr_start'],weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,40,eta_min=lock['lr_end'])
 counts={s:sum(r['storm']==s for r in records) for s in {r['storm'] for r in records}};weights=np.array([1/counts[r['storm']] for r in records],np.float32);weights/=weights.mean()
 save(out/'PLAN.json',dict(config=config,seed=seed,lock_sha256=sha(HERE/'STUDENT_LOCK_J.json'),teacher_lock_sha256=sha(HERE/'teacher_spatial_probe/PSEUDO_LOCK.json') if tl else None,input_channels=22,training_storms=len(counts),training_passes=n,validation_used_for_updates=False))
 trace=[];begin=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 for ep in range(1,41):
  guard();net.train();t=time.perf_counter();values=[]
  for j in range(0,n,2):
   if j==0:order=rng.permutation(n)
   ids=order[j:j+2];x,y,m=[torch.from_numpy(np.array(a[k][ids],copy=True)).cuda().float() for k in ['X','Y','M']]
   k=int(rng.integers(4));flip=bool(rng.integers(2));x=rotate_geometry(x,k,flip)
   y,m=[torch.rot90(v,k,(-2,-1)) for v in [y,m]]
   if flip:y,m=y.flip(-1),m.flip(-1)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x,return_fine=True)
   ce=objective(z,y,m,None,None,'B0');extra=torch.zeros_like(ce)
   if config!='C':
    pp,dm,em=[torch.from_numpy(np.array(kd[key][ids],copy=True)).cuda() for key in ['prob','D','extension']]
    pp,dm,em=[torch.rot90(v,k,(-2,-1)) for v in [pp,dm,em]]
    if flip:pp,dm,em=[v.flip(-1) for v in [pp,dm,em]]
    cell=-(pp*log_mean_probabilities(z,4)).sum(1);dn=dm.sum((1,2));en=em.sum((1,2));dl=(cell*dm).sum((1,2))/dn.clamp_min(1);el=(cell*em).sum((1,2))/en.clamp_min(1)
    extra=torch.where(dn>=10,.5*dl,0)
    if config in ['E','I','J']:extra=torch.where((dn>=10)&(en>=10),.25*dl+.25*el,extra)
   loss=((ce+extra)*torch.from_numpy(weights[ids]).cuda()).mean();assert torch.isfinite(loss)
   opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),5);assert torch.isfinite(gn);opt.step();values.append([float(loss.detach()),float(ce.mean().detach()),float(extra.mean().detach()),float(gn)])
  sched.step();torch.cuda.synchronize();elapsed=time.perf_counter()-t;v=np.mean(values,axis=0);trace.append(dict(epoch=ep,seconds=elapsed,loss=float(v[0]),CE=float(v[1]),KD=float(v[2]),gradient_norm=float(v[3]),lr=sched.get_last_lr()[0]))
  if ep in [40]:torch.save(dict(model=net.state_dict(),config=config,seed=seed,epoch=ep,input_channels=22,lock_sha256=sha(HERE/'STUDENT_LOCK_J.json')),out/f'MODEL_epoch{ep}.pt')
  save(out/'TRAJECTORY.json',trace);progress=dict(status='TRAINING',config=config,seed=seed,epoch=ep,elapsed_seconds=time.perf_counter()-begin,latest=trace[-1]);save(HERE/'TRAINING_PROGRESS.json',progress)
  if ep%5==0:print(json.dumps(progress),flush=True)
 result=dict(status='COMPLETE',config=config,seed=seed,epochs=40,training_seconds=sum(t['seconds'] for t in trace),wall_seconds=time.perf_counter()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),checkpoints={p.name:sha(p) for p in out.glob('MODEL*.pt')},new_confirmation_labels_read=False)
 save(out/'RESULT.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()

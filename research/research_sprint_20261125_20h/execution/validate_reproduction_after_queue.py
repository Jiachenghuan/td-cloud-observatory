"""Controller-requested delivery verification, after all formal GPU work only."""
from pathlib import Path
import sys,os,time,json,subprocess,hashlib
sys.dont_write_bytecode=True
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;ADAPTER=HERE.parent/'reproduce_training.py';DEST=ROOT/'reproductions/sprint_student_validation'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 while not all(p.exists() for p in [HERE/'CORE_QUEUE_COMPLETE.json',HERE/'BLIND_QUEUE_COMPLETE.json']):
  assert time.time()<1795662215,'Science reserve reached before reproduction validation';time.sleep(10)
 assert not DEST.exists(),'Requested reproduction destination already exists; never overwrite'
 assert DEST.resolve().is_relative_to((ROOT/'reproductions').resolve())
 plan=dict(status='DELIVERY_VALIDATION_ONLY',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),destination=str(DEST),adapter_sha256=sha(ADAPTER),core_queue_sha256=sha(HERE/'CORE_QUEUE_COMPLETE.json'),blind_queue_sha256=sha(HERE/'BLIND_QUEUE_COMPLETE.json'),config='I',seed=2026111201,method_selection_or_statistics_changed=False,scope='Explicit controller-requested separate reproduction directory outside archived research; all validation receipts kept in sprint execution')
 (HERE/'REPRODUCTION_STUDENT_VALIDATION_PLAN.json').write_text(json.dumps(plan,indent=2))
 start=time.perf_counter()
 with (HERE/'reproduction_student_validation.log').open('w',encoding='utf8') as log:
  result=subprocess.run([sys.executable,str(ADAPTER),'--stage','student','--config','I','--seed','2026111201','--run','--output',str(DEST)],stdout=log,stderr=subprocess.STDOUT)
 assert result.returncode==0,'Reproduction wrapper failed; original models unchanged; see validation log'
 assert sha(ADAPTER)==plan['adapter_sha256'],'Adapter changed during validation'
 import numpy as np,torch
 torch.set_num_threads(2);comparisons=[]
 for epoch in [20,40]:
  original=HERE/'models/I/seed2026111201'/f'MODEL_epoch{epoch}.pt';reproduced=DEST/'execution/models/I/seed2026111201'/f'MODEL_epoch{epoch}.pt'
  a=torch.load(original,map_location='cpu',weights_only=False)['model'];b=torch.load(reproduced,map_location='cpu',weights_only=False)['model'];assert set(a)==set(b);differences=[]
  for key in a:
   assert a[key].shape==b[key].shape and a[key].dtype==b[key].dtype
   delta=(a[key].double()-b[key].double()).abs();differences.append(dict(name=key,shape=list(a[key].shape),bitwise_equal=torch.equal(a[key],b[key]),max_abs=float(delta.max()) if delta.numel() else 0,mean_abs=float(delta.mean()) if delta.numel() else 0))
  report=dict(epoch=epoch,original_checkpoint_sha256=sha(original),reproduced_checkpoint_sha256=sha(reproduced),all_tensors_bitwise_equal=all(d['bitwise_equal'] for d in differences),max_parameter_abs_difference=max(d['max_abs'] for d in differences),tensors=differences)
  if not report['all_tensors_bitwise_equal']:
   sys.path.insert(0,str(ROOT/'research/final_round_20261112/execution'));from shared_model import SharedGprof,rotate_geometry
   xbank=np.load(HERE/'development_bank/X.npy',mmap_mode='r');indices=[0,len(xbank)//2,len(xbank)-1];predictions=[]
   for state in [a,b]:
    net=SharedGprof().cuda();net.load_state_dict(state);net.eval();batch=[]
    with torch.no_grad():
     for i in indices:
      x=torch.from_numpy(np.array(xbank[i:i+1],dtype=np.float32)).cuda();psum=None
      for k in range(4):
       for flip in [False,True]:
        with torch.autocast('cuda',dtype=torch.bfloat16):prob=net(rotate_geometry(x,k,flip),return_fine=True).softmax(1)
        if flip:prob=prob.flip(-1)
        prob=torch.rot90(prob,-k,(-2,-1));psum=prob if psum is None else psum+prob
      batch.append(torch.nn.functional.avg_pool2d(psum/8,4).cpu().numpy())
    predictions.append(np.concatenate(batch));del net;torch.cuda.empty_cache()
   delta=np.abs(predictions[0]-predictions[1]);report['old_development_input_only_prediction_comparison']=dict(indices=indices,D4_transforms=8,max_abs=float(delta.max()),mean_abs=float(delta.mean()),bank_ready_sha256=sha(HERE/'development_bank/READY.json'),labels_read=False,new_confirmation_used=False)
  comparisons.append(report)
 result=dict(status='COMPLETE_DELIVERY_REPRODUCTION_VALIDATION',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),wall_seconds=time.perf_counter()-start,plan_sha256=sha(HERE/'REPRODUCTION_STUDENT_VALIDATION_PLAN.json'),adapter_sha256=sha(ADAPTER),reproduction_complete_sha256=sha(DEST/'REPRODUCTION_COMPLETE.json'),all_parameters_bitwise_equal=all(x['all_tensors_bitwise_equal'] for x in comparisons),comparisons=comparisons,original_models_overwritten=False,method_selection_or_statistics_changed=False,new_confirmation_used=False)
 (HERE/'REPRODUCTION_STUDENT_VALIDATION.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='comparisons'}),flush=True)
if __name__=='__main__':main()

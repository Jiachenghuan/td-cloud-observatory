"""After immutable development selection and completed fresh IR inputs, predict only."""
from pathlib import Path
import subprocess,sys,time,json,hashlib
HERE=Path(__file__).resolve().parent;DESIGN=HERE.parent/'design';SELECTION=DESIGN/'DEVELOPMENT_SELECTION.json';INPUT=HERE/'confirmation_inputs/READY.json'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 while not all(p.exists() for p in [HERE/'CORE_QUEUE_COMPLETE.json',SELECTION,INPUT]):
  assert time.time()<1795662215,'Science cutoff reached before blind queue dependencies';time.sleep(10)
 selection=json.loads(SELECTION.read_text());jobs=selection['required_confirmation_predictions'];plan=[]
 for job in jobs:
  assert job['tta']=='tta';config=job['config'];seed=job['seed'];epoch=job['epoch'];model=HERE/'checkpoints'/f'B0_seed{seed}_epoch160.pt' if config=='B0' else HERE/'models'/config/f'seed{seed}'/f'MODEL_epoch{epoch}.pt';plan.append(dict(**job,checkpoint=str(model),checkpoint_sha256=sha(model)))
 receipt=dict(status='FROZEN_BEFORE_FRESH_PREDICTIONS',selection_sha256=sha(SELECTION),input_ready_sha256=sha(INPUT),predictor_sha256=sha(HERE/'predict_confirmation_blind.py'),queue_sha256=sha(Path(__file__)),jobs=plan,new_reference_or_support_read=False)
 dest=HERE/'CONFIRMATION_EXECUTION_PLAN.json';assert not dest.exists();dest.write_text(json.dumps(receipt,indent=2))
 for job in plan:
  assert time.time()<1795662215;assert sha(SELECTION)==receipt['selection_sha256'];assert sha(INPUT)==receipt['input_ready_sha256'];assert sha(Path(job['checkpoint']))==job['checkpoint_sha256'];assert sha(HERE/'predict_confirmation_blind.py')==receipt['predictor_sha256']
  config=job['config'];seed=job['seed'];epoch=job['epoch']
  with (HERE/f'predict_confirmation_{config}_{seed}_{epoch}.log').open('w',encoding='utf8') as log:p=subprocess.run([sys.executable,str(HERE/'predict_confirmation_blind.py'),'--config',config,'--seed',str(seed),'--epoch',str(epoch)],stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,f'Blind queue stopped: {config}/{seed}/{epoch}';print('BLIND_JOB_COMPLETE',config,seed,epoch,flush=True)
 receipt.update(status='COMPLETE_BLIND_PREDICTIONS',execution_plan_sha256=sha(dest),UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));(HERE/'BLIND_QUEUE_COMPLETE.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()

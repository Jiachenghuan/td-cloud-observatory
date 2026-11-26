"""Read-only computation/source accounting; contains no fresh reference payload access."""
from pathlib import Path
import json,time,hashlib,shutil
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 fits=[];predictions=[]
 for p in sorted((HERE/'models').glob('*/seed*/RESULT.json')):
  r=read(p);plan=read(p.parent/'PLAN.json');fits.append(dict(file=str(p),result_sha256=sha(p),config=r['config'],seed=r['seed'],training_seconds=r['training_seconds'],wall_seconds=r['wall_seconds'],lock_sha256=plan['lock_sha256'],teacher_lock_sha256=plan['teacher_lock_sha256'],checkpoint_sha256=r['checkpoints']))
 for kind in ['development_predictions','confirmation_predictions']:
  for p in sorted((HERE/kind).glob('*/seed*/PRED_epoch*.json')):
   r=read(p);predictions.append(dict(kind=kind,file=str(p),config=r['config'],seed=r['seed'],epoch=r['epoch'],seconds=r['seconds'],prediction_sha256=r['prediction_sha256'],checkpoint_sha256=r['checkpoint_sha256']))
 source=read(HERE/'source/RESOURCE_LEDGER.json');progress=read(HERE/'source/PROGRESS.json');teacher=read(HERE/'teacher/PSEUDO_LOCK.json')
 result=dict(status='COMPLETE_CORE_AND_BLIND_INFERENCE' if (HERE/'BLIND_QUEUE_COMPLETE.json').exists() else 'RUNNING',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),completed_fits=len(fits),completed_development_predictions=sum(p['kind']=='development_predictions' for p in predictions),completed_confirmation_predictions=sum(p['kind']=='confirmation_predictions' for p in predictions),formal_training_seconds=sum(f['training_seconds'] for f in fits),formal_prediction_wall_seconds=sum(p['seconds'] for p in predictions),completed_fit_wall_seconds=sum(f['wall_seconds'] for f in fits),engineering_probe_GPU_reserve_seconds=60,probe_accounting='Conservative60s reserve for two12step feasibility probes; excludes no formal fit, no fresh labels',teacher_successful_CPU_wall_seconds=teacher['seconds'],teacher_failed_attempts=['teacher/TEACHER_ATTEMPT_1_FAILURE.json'],source_resources=source,source_progress=progress,C_free_bytes=shutil.disk_usage(HERE).free,fits=fits,predictions=predictions,new_confirmation_outcomes_read_by_accounting=False,scope='Completed jobs only; active-job runtime excluded until result commits. Formal training timers include their CPU/IO overhead. Prediction timers are wallseconds with exclusive GPU process; not utilization-integrated GPU time.')
 (HERE/'EXECUTION_LEDGER.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['status','completed_fits','completed_development_predictions','completed_confirmation_predictions','formal_training_seconds','formal_prediction_wall_seconds']},indent=2))
if __name__=='__main__':main()

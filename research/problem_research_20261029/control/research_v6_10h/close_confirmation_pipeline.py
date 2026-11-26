"""Complete the already-authorized fixed comparison even if chat service pauses."""
from pathlib import Path
import json,subprocess,sys,time
HERE=Path(__file__).resolve().parent;logs=HERE/'confirmation_pipeline_logs';logs.mkdir(exist_ok=True);CPU=HERE.parents[1]/'design/research_v6_10h/expanded_training_v1'
def run(script):
 with (logs/(Path(script).stem+'.log')).open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/script)],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Confirmation pipeline {script} failed')
 print('CONFIRMATION_STEP_COMPLETE',script,flush=True)
while not ((HERE/'expanded_neural_logs/ALL_COMPLETE.json').exists() and (HERE/'raw_motion_combination_logs/ALL_COMPLETE.json').exists() and (HERE/'information_control_logs/ALL_COMPLETE.json').exists() and (HERE/'pointmatched_logs/ALL_COMPLETE.json').exists() and (HERE/'motion_confirmation_logs/ALL_COMPLETE.json').exists() and all((CPU/n/'OOF_COMPLETE.json').exists() for n in ['HGB','CatBoost'])):time.sleep(15)
if not (HERE/'CONFIRMATION_LOCK.json').exists():run('freeze_confirmation.py')
if not (HERE/'MOTION_SECONDARY_LOCK.json').exists():run('freeze_motion_secondary.py')
if not (HERE/'final_neural_logs/ALL_COMPLETE.json').exists():run('run_final_neural.py')
while not all((CPU/n/'EXTERNAL_PREDICTIONS_READY.json').exists() for n in ['HGB','CatBoost']):time.sleep(15)
if not (HERE/'fresh_confirmation_v1/RESULT.json').exists():run('evaluate_fresh.py')
if not (HERE/'fresh_confirmation_v1/MOTION_SECONDARY_RESULT.json').exists():run('analyze_motion_confirmation.py')
(logs/'ALL_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_FROZEN_EXTERNAL_COMPARISON',finished_unix=time.time())))

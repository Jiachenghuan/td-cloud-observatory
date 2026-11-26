from pathlib import Path
import sys,subprocess,json,time
HERE=Path(__file__).resolve().parent;logs=HERE/'final_neural_logs';logs.mkdir(exist_ok=True)
spec=json.loads((HERE/'CONFIRMATION_LOCK.json').read_text());plan=json.loads((HERE/'expanded_neural_logs/PLAN.json').read_text())
for name,args in plan['jobs']:
 marker=logs/f'COMPLETE_{name}.json'
 if marker.exists():continue
 command=[sys.executable,'-X','utf8',str(HERE/'train_expanded.py'),'--manifest',spec['training_membership'],'--name',name,'--geometry','1','--stage','final',*args]
 with (logs/f'{name}.log').open('w',encoding='utf8') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Final neural{name} failed')
 marker.write_text(json.dumps(dict(status='COMPLETE_FROZEN_FULL_FIT_AND_FEATURE_ONLY_PREDICTION',finished_unix=time.time())));print('FINAL_NEURAL_COMPLETE',name,flush=True)
(logs/'ALL_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_ALL_FEATURE_ONLY_PREDICTIONS',finished_unix=time.time())))

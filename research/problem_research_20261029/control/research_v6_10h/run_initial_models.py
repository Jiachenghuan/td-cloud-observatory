"""Bounded structural comparisons fixed before their results are inspected."""
from pathlib import Path
import json,subprocess,sys,time
HERE=Path(__file__).resolve().parent
jobs=[
 ['--mode','wv_time','--loss','mse','--context','0'],
 ['--mode','wv_time','--loss','ce'],
 ['--mode','wv_time','--loss','multiscale'],
 ['--mode','wv_time','--loss','mse','--hierarchical','1'],
 ['--mode','wv_current','--loss','mse'],
 ['--mode','short_time','--loss','mse'],
 ['--mode','wv_motion','--loss','mse'],
]
logs=HERE/'initial_logs';logs.mkdir(exist_ok=True)
(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Separate local vs contextual learning, loss, hierarchical output, history, spectrum and alignment. Development only.',created_unix=time.time()),indent=2))
for i,job in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:
  result=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_multiscale.py'),*job],stdout=f,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError(f'Job {i} failed; inspect log')
 marker.write_text(json.dumps(dict(job=job,status='COMPLETE',finished_unix=time.time())))
 print('COMPLETE',i,job,flush=True)

from pathlib import Path
import sys,subprocess,json,time
HERE=Path(__file__).resolve().parent;logs=HERE/'gprof_logs';logs.mkdir(exist_ok=True)
jobs=[['--loss','ce'],['--loss','mse']]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Official sourced 10M-parameter strong neural backbone; two proper composition objectives',created_unix=time.time()),indent=2))
while not (HERE/'profile_logs/COMPLETE_5.json').exists():time.sleep(15)
for i,job in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_gprof.py'),*job],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'GPROF job {i} failed')
 marker.write_text(json.dumps(dict(job=job,status='COMPLETE',finished_unix=time.time())))
 print('GPROF_COMPLETE',i,job,flush=True)

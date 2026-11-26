"""Complete the predeclared factorial after its permissive pilot continuation."""
from pathlib import Path
import json,time,subprocess,sys
HERE=Path(__file__).resolve().parent;logs=HERE/'alignment_full_logs';logs.mkdir(exist_ok=True)
pilot=json.loads((HERE/'alignment_pilot_logs/PILOT_SUMMARY.json').read_text())
assert pilot['continue_full_folds']
jobs=[['--alignment',align,'--native-weight',str(weight)] for weight,align in [(0,'none'),(0,'learned'),(1,'none'),(1,'learned')]]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Pilot passes predeclared resource-continuation criterion at160epochs. Complete every factorial cell across all original40developmentstorms. Pilot fold0 is reused exactly, not retrained. Negative interaction so far is retained; no fresh labels accessed.',created_unix=time.time()),indent=2))
while not (HERE/'measure_logs/COMPLETE_2.json').exists():time.sleep(15)
for i,args in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_native.py'),*args],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Alignment full factorial{i} failed')
 marker.write_text(json.dumps(dict(args=args,status='COMPLETE_FULL_FIVEFOLD',finished_unix=time.time())))
 print('ALIGNMENT_FULL_COMPLETE',i,flush=True)

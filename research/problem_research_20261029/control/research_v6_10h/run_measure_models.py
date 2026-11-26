from pathlib import Path
import sys,subprocess,json,time
HERE=Path(__file__).resolve().parent;logs=HERE/'measure_logs';logs.mkdir(exist_ok=True)
jobs=[['--kind','direct'],['--kind','mixture'],['--kind','direct','--marginal','1']]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Learn subpixel joint spectral-time distribution, conditional mixture vs direct fraction, and preserve-marginals/remove-pairing control',created_unix=time.time()),indent=2))
while not (HERE/'alignment_pilot_logs/COMPLETE_3.json').exists():time.sleep(15)
for i,job in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_measure.py'),*job],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Measure job {i} failed')
 marker.write_text(json.dumps(dict(job=job,status='COMPLETE',finished_unix=time.time())))
 print('MEASURE_COMPLETE',i,job,flush=True)

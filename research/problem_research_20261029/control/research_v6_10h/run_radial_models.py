from pathlib import Path
import sys,subprocess,json,time
HERE=Path(__file__).resolve().parent;logs=HERE/'radial_logs';logs.mkdir(exist_ok=True)
jobs=[['--kind',kind,'--radial-weight',str(weight)] for kind,weight in [('cartesian',0),('radial',0),('cartesian',1),('radial',1)]]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Matched-capacity2x2 geometric-context by supervised-scale factorial. Old v5 already tested radial absolute loss, so neither polar pooling nor radial auxiliary supervision is claimed new. Test actual added organization retrieval value.',created_unix=time.time(),fresh_external_labels_read=False),indent=2))
while not (HERE/'alignment_full_logs/COMPLETE_3.json').exists():time.sleep(15)
assert (HERE/'RADIAL_IMPLEMENTATION_CHECK.json').exists()
for i,job in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_radial.py'),*job],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Radial job{i} failed')
 marker.write_text(json.dumps(dict(job=job,status='COMPLETE',finished_unix=time.time())));print('RADIAL_COMPLETE',i,flush=True)

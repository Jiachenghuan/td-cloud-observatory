from pathlib import Path
import sys,subprocess,json,time
HERE=Path(__file__).resolve().parent;logs=HERE/'refinement_logs';logs.mkdir(exist_ok=True)
jobs=[
 ('train_profile.py',['--naux','7','--target-set','surface_repeat']),
 ('train_profile.py',['--naux','7','--target-set','vertical_only']),
 ('train_profile.py',['--naux','7','--shuffle','2']),
 ('train_subtypes.py',['--kind','profile7']),
 ('train_subtypes.py',['--kind','surface1']),
 ('train_subtypes.py',['--kind','random']),
 ('train_multiscale.py',['--mode','wv_time','--loss','ce','--seed','2026110611']),
 ('train_profile.py',['--naux','7','--seed','2026110611']),
 ('train_multiscale.py',['--mode','wv_time','--loss','ce','--seed','2026110621']),
 ('train_profile.py',['--naux','7','--seed','2026110621'])
]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Isolate vertical information from surface intensity, match support under random auxiliary controls, compare fold-local profile subtype learning, and paired seed replication of the early aux7 lead',created_unix=time.time(),retrospective_access=False),indent=2))
while not (HERE/'alignment_full_logs/COMPLETE_3.json').exists():time.sleep(15)
assert (HERE/'subtype_targets_v1/RESULT.json').exists()
for i,(script,job) in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/script),*job],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Refinement job {i} failed')
 marker.write_text(json.dumps(dict(script=script,job=job,status='COMPLETE',finished_unix=time.time())))
 print('REFINEMENT_COMPLETE',i,script,job,flush=True)

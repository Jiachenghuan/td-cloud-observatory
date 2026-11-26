"""Fixed six-way structural test, waits for the root GPU lane to finish."""
from pathlib import Path
import subprocess,sys,json,time
HERE=Path(__file__).resolve().parent;logs=HERE/'profile_logs';logs.mkdir(exist_ok=True)
jobs=[['--kind','aux','--naux','7'],['--kind','aux','--naux','28'],['--kind','conditioned','--naux','28'],['--kind','bottleneck','--naux','28'],['--kind','aux','--naux','28','--shuffle','1'],['--kind','bottleneck','--naux','28','--aux-weight','4']]
plan=dict(jobs=jobs,reason='Rate-only multitask, rate+occupancy multitask, conditioned decoder, semantic bottleneck, shuffled auxiliary association, stronger bottleneck supervision',created_unix=time.time(),retrospective_access=False)
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(plan,indent=2))
while not (HERE/'initial_logs/COMPLETE_6.json').exists():time.sleep(15)
assert (HERE/'profile_targets_v1/DEV_OCCUPANCY.npz').exists()
for i,job in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_profile.py'),*job],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Profile job {i} failed')
 marker.write_text(json.dumps(dict(job=job,status='COMPLETE',finished_unix=time.time())))
 print('PROFILE_COMPLETE',i,job,flush=True)

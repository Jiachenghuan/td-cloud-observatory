from pathlib import Path
import json,time,subprocess,sys
HERE=Path(__file__).resolve().parent;logs=HERE/'alignment_pilot_logs';logs.mkdir(exist_ok=True)
jobs=[['--alignment',align,'--native-weight',str(weight),'--folds','0'] for weight,align in [(0,'none'),(0,'learned'),(1,'none'),(1,'learned')]]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='2x2 pilot: geometric cloud-to-ground alignment versus preserving native categorical locations, with identical22channel inputs and architecture. Existing coarse-only and spatial-label-null controls remain queued. Only8developmentstorms in pilot; no independent significance claim. Full fivefold continuation if the joint branch provides an actual useful signal.',created_unix=time.time(),fresh_external_access=False),indent=2))
while not (HERE/'gprof_logs/COMPLETE_1.json').exists():time.sleep(15)
for i,args in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_native.py'),*args],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Alignment pilot{i} failed')
 marker.write_text(json.dumps(dict(args=args,status='COMPLETE_PILOT_FOLD_ONLY',finished_unix=time.time())));print('ALIGNMENT_PILOT_COMPLETE',i,flush=True)

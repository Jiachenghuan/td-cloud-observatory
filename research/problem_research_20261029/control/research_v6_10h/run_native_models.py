from pathlib import Path
import sys,json,time,subprocess
HERE=Path(__file__).resolve().parent;logs=HERE/'native_logs';logs.mkdir(exist_ok=True)
jobs=[['--backbone','measure'],['--backbone','measure','--shuffle','1'],['--backbone','measure','--profile','1'],['--backbone','gprof']]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Test whether averaging reference labels too early discards the spectral/location association needed to separate rain types; compare native-location supervision against exact within-cell spatial null and official strong backbone.',created_unix=time.time(),fresh_external_access=False),indent=2))
while not (HERE/'information_logs/COMPLETE_2.json').exists():time.sleep(15)
for i,args in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_native.py'),*args],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Native job{i} failed')
 marker.write_text(json.dumps(dict(args=args,status='COMPLETE',finished_unix=time.time())));print('NATIVE_COMPLETE',i,flush=True)

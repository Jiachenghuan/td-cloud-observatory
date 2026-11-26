from pathlib import Path
import sys,json,time,subprocess
HERE=Path(__file__).resolve().parent;logs=HERE/'information_logs';logs.mkdir(exist_ok=True)
jobs=[('train_multiscale.py',['--mode','wv_time','--loss','ce','--context','0','--width','144']),('train_information.py',['--ablation','spectral_duplicate']),('train_information.py',['--ablation','current_repeat'])]
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(dict(jobs=jobs,reason='Separate spatial context from parameter count (750660 context versus760468 local), B10 from duplicated available band information, and history from repeated current observations. Profile controls preserve seven targets and exact model capacity.',created_unix=time.time(),fresh_external_access=False),indent=2))
while not (HERE/'parallax_logs/COMPLETE_4.json').exists():time.sleep(15)
for i,(script,args) in enumerate(jobs):
 marker=logs/f'COMPLETE_{i}.json'
 if marker.exists():continue
 with (logs/f'run{i}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/script),*args],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Information job {i} failed')
 marker.write_text(json.dumps(dict(script=script,args=args,status='COMPLETE',finished_unix=time.time())));print('INFORMATION_COMPLETE',i,flush=True)

from pathlib import Path
import json,time,subprocess,sys
HERE=Path(__file__).resolve().parent;logs=HERE/'pointmatched_logs';logs.mkdir(exist_ok=True)
name='aligned_coarse_pointmatched';args=['--architecture','native_measure','--alignment','none','--native-weight','0','--batch','2','--pointwise-control','1']
while not ((HERE/'expanded_neural_logs/ALL_COMPLETE.json').exists() and (HERE/'motion_confirmation_logs/ALL_COMPLETE.json').exists()):time.sleep(15)
planfile=HERE/'expanded_neural_logs/PLAN.json';plan=json.loads(planfile.read_text())
if name not in [n for n,a in plan['jobs']]:plan['jobs'].append([name,args]);plan['controls'].append(name);planfile.write_text(json.dumps(plan,indent=2),encoding='utf8')
if not (logs/'ALL_COMPLETE.json').exists():
 with (logs/'train.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_expanded.py'),'--manifest',str(HERE/'expanded_v1/formal87/MEMBERSHIP.json'),'--name',name,'--geometry','1',*args],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError('Pointmatched control failed')
 (logs/'ALL_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_CAPACITY_AND_MAC_MATCHED_FINE_NEIGHBORHOOD_CONTROL',finished_unix=time.time())))
print('POINTMATCHED_COMPLETE',flush=True)

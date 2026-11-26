"""Same-capacity motion controls registered on development signal, before new labels."""
from pathlib import Path
import json,time,sys,subprocess,datetime,hashlib
HERE=Path(__file__).resolve().parent;logs=HERE/'motion_confirmation_logs';logs.mkdir(exist_ok=True)
jobs=[('context_motion_vector',['--architecture','context','--mode','wv_motion','--loss','mse','--flow-vectors','1']),('context_eulerian',['--architecture','context','--mode','wv_eulerian_motion','--loss','mse','--flow-vectors','1']),('context_repeat_current',['--architecture','context','--mode','wv_repeat_motion','--loss','mse','--flow-vectors','1'])]
plan=dict(status='REGISTERED_BEFORE_FRESH_LABEL_ACCESS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reason='Expanded motion model G=.0357974 is better than initial generic temporal results. Test alignment and temporal information with identical46derived channels, model capacity, MSE loss, folds and optimization; no fresh score inspected.',jobs=jobs,contrasts=[['context_motion_vector','context_eulerian'],['context_motion_vector','context_repeat_current']],analysis='Secondary preregistered scientific contrasts. Use pairedstorm bootstrap and two-sided paired sign permutation tests with Holm correction across these2G contrasts. Do not replace the alreadyfrozen primary candidate-versus-strongest-comparator rule. Require original10percent/.005/MSE effect gate as well as correctedp<.05 for strong secondary effect claims.',input='Eulerian control has unwarped past spectral maps/differences andactual jointvalidity, retainingidenticalflow/confidence; seeEULERIAN_CONTROL_CORRECTION.json. Current-only control duplicates current maps into both history slots, recomputes zero differences and validity. Same46channels and2geometry fields.',fresh_external_labels_read=False)
if not (logs/'PLAN.json').exists():(logs/'PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
while not (HERE/'expanded_neural_logs/COMPLETE_aligned_coarse_none.json').exists():time.sleep(15)
main=HERE/'expanded_neural_logs/PLAN.json';q=json.loads(main.read_text());existing={n for n,args in q['jobs']}
for name,args in jobs:
 if name not in existing:q['jobs'].append([name,args]);q['main_baselines'].append(name)
q['pre_external_motion_control_amendment']=str((logs/'PLAN.json').resolve());main.write_text(json.dumps(q,indent=2),encoding='utf8')
for name,args in jobs:
 marker=logs/f'COMPLETE_{name}.json'
 if marker.exists():continue
 with (logs/f'{name}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_expanded.py'),'--manifest',str(HERE/'expanded_v1/formal87/MEMBERSHIP.json'),'--name',name,'--geometry','1',*args],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Matched motion control{name} failed')
 marker.write_text(json.dumps(dict(status='COMPLETE_MATCHED_CAPACITY_CV',finished_unix=time.time())));print('MOTION_CONTROL_COMPLETE',name,flush=True)
(logs/'ALL_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_PRE_EXTERNAL_MATCHED_MOTION_CONTROLS',finished_unix=time.time())))

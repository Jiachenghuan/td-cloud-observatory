"""Close the interrupted experiment with shared-cohort strong comparisons."""
from pathlib import Path
import json,time,subprocess,sys
HERE=Path(__file__).resolve().parent;manifest=HERE/'expanded_v1/formal87/MEMBERSHIP.json';logs=HERE/'expanded_neural_logs';logs.mkdir(exist_ok=True)
while not (HERE/'radial_logs/COMPLETE_3.json').exists():time.sleep(15)
jobs=[
 ('local144',['--architecture','context','--width','144','--context','0']),
 ('context64',['--architecture','context']),
 ('context_motion',['--architecture','context','--mode','wv_motion','--loss','mse']),
 ('profile7',['--architecture','profile']),
 ('aligned_coarse_none',['--architecture','native_measure','--alignment','none','--native-weight','0','--batch','2']),
 ('aligned_coarse_learned',['--architecture','native_measure','--alignment','learned','--native-weight','0','--batch','2']),
 ('aligned_native_none',['--architecture','native_measure','--alignment','none','--native-weight','1','--batch','2']),
 ('aligned_native_learned',['--architecture','native_measure','--alignment','learned','--native-weight','1','--batch','2']),
]
radial=[]
for weight in [0,1]:
 path=HERE/'radial_v1'/f'radial_R{weight}_w64_s2026110601/RESULT.json';r=json.loads(path.read_text());g=r['best_macro']['radial_G'];m=r['best_macro']['cell_MSE']
 if g<.044126229636450534 or (m<.0307490936846724 and g<.047):radial.append((weight,g,m))
for weight,g,m in radial:
 for kind in ['cartesian','radial']:jobs.append((f'{kind}_R{weight}',['--architecture','radial','--kind',kind,'--radial-weight',str(weight)]))
jobs.append(('gprof_ce',['--architecture','gprof','--batch','2','--lr','0.0003','--stable-mixture-ce','1']))
plan=dict(status='FROZEN_SHARED_COHORT_NEURAL_JOBS',jobs=jobs,created_unix=time.time(),membership=str(manifest.resolve()),input_geometry='Identical2HSDview fields appended to all main baselines and candidates',stage1_radial_continuation='Retain radial family only if old40 selectedG improves aux7, or MSE improves native-aligned whileG<.047. This prioritizes evidence, not novelty preference.',radial_continued=radial,purpose='Complete existing shared training and sealed external comparison after coordinator capacity interruption; no new hyperparameter sweep.',candidates=['profile7','aligned_native_learned']+[f'radial_R{w}' for w,_,_ in radial],main_baselines=['local144','context64','context_motion','gprof_ce','HGB','CatBoost'],controls=['aligned_coarse_none','aligned_coarse_learned','aligned_native_none'],fresh_external_labels_read=False)
pp=logs/'PLAN.json'
if pp.exists():
 existing=json.loads(pp.read_text());assert existing['jobs'][:len(jobs)]==json.loads(json.dumps(jobs)) and existing['membership']==plan['membership']
else:pp.write_text(json.dumps(plan,indent=2),encoding='utf8')
for i,(name,args) in enumerate(jobs):
 marker=logs/f'COMPLETE_{name}.json'
 if marker.exists():continue
 command=[sys.executable,'-X','utf8',str(HERE/'train_expanded.py'),'--manifest',str(manifest),'--name',name,'--geometry','1',*args]
 with (logs/f'{name}.log').open('w',encoding='utf8') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Expanded neural {name} failed; inspect log')
 marker.write_text(json.dumps(dict(status='COMPLETE_COMMON_COHORT_CV',name=name,finished_unix=time.time())));print('EXPANDED_NEURAL_COMPLETE',name,flush=True)
(logs/'ALL_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_ALL_COMMON_COHORT_NEURAL_CV',names=[x[0] for x in jobs],finished_unix=time.time())))

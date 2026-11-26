"""Match spectral/history ablations to the development-selected final family."""
from pathlib import Path
import json,time,subprocess,sys,datetime,hashlib
HERE=Path(__file__).resolve().parent;logs=HERE/'information_control_logs';logs.mkdir(exist_ok=True)
assert not (HERE/'fresh_confirmation_v1/UNSEAL_RECEIPT.json').exists()
while not (HERE/'pointmatched_logs/ALL_COMPLETE.json').exists():time.sleep(15)
planfile=HERE/'expanded_neural_logs/PLAN.json';plan=json.loads(planfile.read_text());pool=['aligned_coarse_none','aligned_coarse_learned','aligned_native_none','aligned_native_learned','aligned_coarse_pointmatched'];folder=HERE/'expanded_v1/formal87/models'
records={n:json.loads((folder/n/'RESULT.json').read_text()) for n in pool};selected=min(pool,key=lambda n:(records[n]['best_macro']['radial_G'],records[n]['best_macro']['cell_MSE'],n));args=next(a for n,a in plan['jobs'] if n==selected)
receipt=dict(status='FROZEN_DEVELOPMENT_SELECTED_BACKBONE_FOR_INFORMATION_ABLATIONS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected_distributional=selected,base_args=args,source_result_sha256={n:hashlib.sha256((folder/n/'RESULT.json').read_bytes()).hexdigest() for n in pool},selection='Same developmentG/MSE/tie rule as the registered distributional comparison; no external label access.',fresh_external_labels_read=False)
rp=HERE/'INFORMATION_ABLATION_SELECTION.json'
if rp.exists():assert json.loads(rp.read_text())['selected_distributional']==selected
else:rp.write_text(json.dumps(receipt,indent=2),encoding='utf8')
jobs=[('distributional_noextra_wv',args+['--mode','wv_noextra_wv_raw']),('distributional_current_repeat',args+['--mode','wv_current_repeat_raw'])]
for name,argv in jobs:
 if name not in [n for n,a in plan['jobs']]:plan['jobs'].append([name,argv]);plan['controls'].append(name)
planfile.write_text(json.dumps(plan,indent=2),encoding='utf8')
for name,argv in jobs:
 marker=logs/f'COMPLETE_{name}.json'
 if marker.exists():continue
 with (logs/f'{name}.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_expanded.py'),'--manifest',str(HERE/'expanded_v1/formal87/MEMBERSHIP.json'),'--name',name,'--geometry','1',*argv],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError('Final-backbone information control failed:'+name)
 marker.write_text(json.dumps(dict(status='COMPLETE_MATCHED_FINAL_BACKBONE_INFORMATION_CONTROL',finished_unix=time.time())));print('INFORMATION_CONTROL_COMPLETE',name,flush=True)
import numpy as np
rng=np.random.default_rng(2026110629);common={};all_results={n:{v['key']:v for v in json.loads((folder/n/'RESULT.json').read_text())['results']} for n in [selected,*[n for n,a in jobs]]}
for setting in ['40','40_tta','80','80_tta','160','160_tta']:
 common[setting]={}
 for name,argv in jobs:
  effects={}
  for metric in ['radial_G','cell_MSE']:
   av={v['storm']:v[metric] for v in all_results[selected][setting]['perstorm']};bv={v['storm']:v[metric] for v in all_results[name][setting]['perstorm']};ss=sorted(av);assert len(ss)==40 and ss==sorted(bv);aa=np.array([av[s] for s in ss]);bb=np.array([bv[s] for s in ss]);delta=aa-bb;idx=rng.integers(0,40,(20000,40));effects[metric]=dict(full=float(aa.mean()),ablated=float(bb.mean()),full_minus_ablated=float(delta.mean()),relative_reduction=float(1-aa.mean()/bb.mean()),CI95=np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist())
  common[setting][name]=effects
(HERE/'INFORMATION_ABLATION_CHECKPOINT_ANALYSIS.json').write_text(json.dumps(dict(status='COMPLETE_DEVELOPMENT_COMMON_CHECKPOINT_INFORMATION_ABLATIONS',selected_backbone=selected,results=common,interpretation='Same epochs andTTA within eachrow; original40exploratoryvalidation, notfreshsignificance.'),indent=2),encoding='utf8')
(logs/'ALL_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_SPECTRAL_AND_HISTORY_ATTRIBUTION_ON_SELECTED_BACKBONE',selected_distributional=selected,finished_unix=time.time())))

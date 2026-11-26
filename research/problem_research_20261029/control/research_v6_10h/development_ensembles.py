"""Fixed equal-weight ensembles are strong controls, not a novel contribution."""
from pathlib import Path
import json,itertools,numpy as np
import train_multiscale as base
import organization_diagnostics as org
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent

def main():
 out=HERE/'ensemble_diagnostics_v1';out.mkdir(exist_ok=True);original=base.old.rows(False);lookup={str(t):i for i,t in enumerate(original['tie'])};predictions={};meta=None
 sources=dict(context_ce=HERE/'multiscale_v1/wv_time_ce_C1_H0_w64_s2026110601',context_motion=HERE/'multiscale_v1/wv_motion_mse_C1_H0_w64_s2026110601',profile_aux7=HERE/'profile_v1/wv_time_aux7_L1_ce_shuffle0_w64_s2026110601',gprof_ce=HERE/'gprof_v1/wv_time_ce_s2026110601')
 for name,folder in sources.items():
  result=json.loads((folder/'RESULT.json').read_text())
  with np.load(folder/'OOF.npz') as z:
   if meta is None:meta={k:z[k].copy() for k in ['storm','pass_id','tie']}
   else:
    for k in meta:np.testing.assert_array_equal(meta[k],z[k])
   predictions[name]=z[str(result['selected_epoch'])].copy()
 with np.load(BASE/'design/research_v5_temporal/wv_motion_v1/OOF_PREDICTIONS.npz') as z:
  for k in meta:np.testing.assert_array_equal(meta[k],z[k])
  predictions['hgb_motion']=z['HGB4_normalized'].copy()
 rows=np.asarray([lookup[str(t)] for t in meta['tie']]);d={k:v[rows] for k,v in original.items()};evaluations={};recipes={}
 for k,p in predictions.items():evaluations[k]=dict(**base.old.metrics(d,p),organization=org.evaluate(d,p));recipes[k]={k:1.}
 for a,b in itertools.combinations(list(predictions),2):
  k=a+'__'+b;predictions[k]=(predictions[a]+predictions[b])/2;evaluations[k]=dict(**base.old.metrics(d,predictions[k]),organization=org.evaluate(d,predictions[k]));recipes[k]={a:.5,b:.5}
 baseline=[k for k in evaluations if 'profile_aux7' not in k];candidate=[k for k in evaluations if 'profile_aux7' in k];key=lambda k:(evaluations[k]['macro']['radial_G'],evaluations[k]['macro']['cell_MSE']);best_base=min(baseline,key=key);best_candidate=min(candidate,key=key)
 base.save(out/'RESULT.json',dict(status='EXPLORATORY_DEVELOPMENT_ENSEMBLE_CONTROLS',rule='All10 fixed equal-weight pairs of5 declared complete models, plus5 singles; no fitted stacking or tuned continuous weights. Selection on development is exploratory.',recipes=recipes,evaluations=evaluations,best_non_profile=best_base,best_profile=best_candidate,novelty='None; ensemble gains cannot be labeled a new retrieval mechanism.',fresh_external_labels_read=False))
 np.savez_compressed(out/'OOF.npz',**predictions,**meta)
 print(json.dumps(dict(best_baseline=best_base,baseline=evaluations[best_base]['macro'],best_candidate=best_candidate,candidate=evaluations[best_candidate]['macro'],all_G={k:v['macro']['radial_G'] for k,v in evaluations.items()})),flush=True)

if __name__=='__main__':main()

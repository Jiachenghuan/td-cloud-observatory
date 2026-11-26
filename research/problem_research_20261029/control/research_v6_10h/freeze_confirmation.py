"""Choose fixed predictions using development only, before fresh label access."""
from pathlib import Path
import json,datetime,itertools,numpy as np
import train_multiscale as b
import expanded_data as data
from analyze_development_v6 import paired
HERE=Path(__file__).resolve().parent;EXP=HERE/'expanded_v1/formal87';CPU=HERE.parents[1]/'design/research_v6_10h/expanded_training_v1'

def main():
 assert (HERE/'expanded_neural_logs/ALL_COMPLETE.json').exists()
 plan=json.loads((HERE/'expanded_neural_logs/PLAN.json').read_text());manifest=EXP/'MEMBERSHIP.json';names=[v[0] for v in plan['jobs']];d0=b.old.rows(False);lookup={str(t):i for i,t in enumerate(d0['tie'])};target=None;preds={};records={}
 for name in names+['HGB','CatBoost']:
  if name in names:
   folder=EXP/'models'/name;res=json.loads((folder/'RESULT.json').read_text());fp=folder/'OOF.npz';key=res['selected_key'];kind='neural'
  else:folder=CPU/name;fp=folder/'OOF.npz';key='pred';kind='tree';res={}
  with np.load(fp) as z:
   ties=z['tie'].copy();p=z[key].copy()
  if target is None:target={k:v[np.array([lookup[str(t)] for t in ties])] for k,v in d0.items()}
  else:np.testing.assert_array_equal(target['tie'],ties)
  assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
  preds[name]=p;records[name]=dict(kind=kind,path=str(folder.resolve()),OOF_sha256=data.sha(fp),selected_key=key,selected_epoch=res.get('selected_epoch'),selected_tta=res.get('selected_tta'),metrics=b.old.metrics(target,p))
 candidates=[n for n in plan['candidates'] if n in preds];baselines=[n for n in preds if n not in candidates];recipes={}
 # The same fixed equal-weight two-model rule is available to controls and methods.
 # A blend is an engineering combination, never the proposed scientific novelty.
 for name in preds:recipes[name]=dict(members=[name],weights=[1.],group='candidate' if name in candidates else 'baseline')
 for a,c in itertools.combinations(baselines,2):recipes[a+'__'+c]=dict(members=[a,c],weights=[.5,.5],group='baseline')
 for a in candidates:
  for c in baselines:recipes[a+'__'+c]=dict(members=[a,c],weights=[.5,.5],group='candidate')
 for name,r in recipes.items():r['development']=b.old.metrics(target,sum(w*preds[n] for n,w in zip(r['members'],r['weights'])))
 score=lambda n:(recipes[n]['development']['macro']['radial_G'],recipes[n]['development']['macro']['cell_MSE'],n)
 baseline=min([n for n,r in recipes.items() if r['group']=='baseline'],key=score);bm=recipes[baseline]['development']['macro']
 eligible=[n for n,r in recipes.items() if r['group']=='candidate' and r['development']['macro']['cell_MSE']<=1.02*bm['cell_MSE']]
 candidate=min(eligible or [n for n,r in recipes.items() if r['group']=='candidate'],key=score)
 comp=paired(recipes[candidate]['development']['perstorm'],recipes[baseline]['development']['perstorm'],'radial_G')
 spec=dict(status='FROZEN_BEFORE_ANY_FRESH_EXTERNAL_LABEL_ACCESS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_membership=str(manifest.resolve()),training_membership_sha256=data.sha(manifest),prediction_membership=str(manifest.resolve()),neural_models=[str((EXP/'models'/n).resolve()) for n in names],records=records,recipes=recipes,principal_candidate=candidate,principal_comparator=baseline,development_principal_comparison=comp,selection='Development G minimum with candidate fourclassMSE<=1.02 strongest comparator; fallback lowestG if none pass MSE. Comparator is best single or fixed50/50 generic pair; candidate has same fixedpair option. All final configs selected only on original40 heldoutstorm predictions with identical added47trainingstorms.',confirmatory_gate=dict(relative_G_reduction_at_least=.10,absolute_G_reduction_at_least=.005,MSE_ratio_at_most=1.02,paired_storm_95CI_upper_below=0,bootstrap_repetitions=50000,bootstrap_seed=2026110627),secondary='Frozen organization and secondary structure protocols; descriptive only, no new independent significance claims. No further tuning after unsealing.',reporting='Show primary frozen comparison and every single-model baseline; negative result retained. Ensemble benefit is not architecture novelty.',fresh_external_labels_read=False)
 path=HERE/'CONFIRMATION_LOCK.json'
 if path.exists():raise RuntimeError('Confirmation already locked; do not silently revise')
 b.save(path,spec);print(json.dumps(dict(candidate=candidate,baseline=baseline,development=comp,neural_models=len(names))),flush=True)

if __name__=='__main__':main()

from pathlib import Path
import json,numpy as np
import train_multiscale as b
from organization_diagnostics import evaluate
HERE=Path(__file__).resolve().parent;rng=np.random.default_rng(2026110628)

def main():
 original=b.old.rows(False);lookup={str(t):i for i,t in enumerate(original['tie'])};sets={}
 # Explicit paths keep factor levels readable and avoid name-dependent selection.
 sets['native_by_alignment']={('N' if n else 'C')+('h' if h else '0'):HERE/'native_v1'/f"measure_native{n}_profile0_shuffle0_s2026110601_align{'learned' if h else 'none'}" for n in [0,1] for h in [0,1]}
 sets['radial_by_structure_loss']={('N' if w else 'C')+('h' if r else '0'):HERE/'radial_v1'/f"{'radial' if r else 'cartesian'}_R{w}_w64_s2026110601" for w in [0,1] for r in [0,1]}
 results={}
 for name,paths in sets.items():
  predictions={};metrics={}
  for key,path in paths.items():
   with np.load(path/'OOF.npz') as z:
    ix=np.array([lookup[str(t)] for t in z['tie']]);d={k:v[ix] for k,v in original.items()};predictions[key]={str(ep):z[str(ep)].copy() for ep in [40,80,160]}
  for ep in [40,80,160]:
   ev={k:dict(composition=b.old.metrics(d,p[str(ep)]),organization=evaluate(d,p[str(ep)])) for k,p in predictions.items()}
   if name=='native_by_alignment':
    for k,path in paths.items():ev[k]['native']={'perstorm':[r for fold in range(5) for r in json.loads((path/f'NATIVE_METRICS_e{ep}_fold{fold}.json').read_text())['perstorm']]}
   stats={}
   keys=[('composition','radial_G'),('composition','cell_MSE'),('organization','radial_shape_MAE'),('organization','rain_conditional_MSE')]+([('native','pooled_native_NLL'),('native','pooled_native_Brier')] if name=='native_by_alignment' else [])
   for group,metric in keys:
    maps={k:{r['storm']:r[metric] for r in v[group]['perstorm'] if metric in r} for k,v in ev.items()};ss=sorted(set.intersection(*[set(m) for m in maps.values()]));arrays={k:np.array([m[s] for s in ss]) for k,m in maps.items()};delta=(arrays['N0']-arrays['Nh'])-(arrays['C0']-arrays['Ch']);ix=rng.integers(0,len(ss),(20000,len(ss)));stats[metric]=dict(cells={k:float(v.mean()) for k,v in arrays.items()},interaction=float(delta.mean()),CI95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),storms=len(ss))
   metrics[str(ep)]=stats
  results[name]=dict(levels={k:str(v) for k,v in paths.items()},common_epoch_metrics=metrics,interaction_definition='(N0-Nh)-(C0-Ch), positive means the second factor adds greater error reduction when the first factor is active')
 b.save(HERE/'FACTORIAL_INTERACTIONS.json',dict(status='COMPLETE_ORIGINAL40_FIVEFOLD_FACTORIALS',results=results,scope='Exploratory; repeated development selection, not fresh significance. Common epochs prevent checkpoint changes from masquerading as factor effects.',fresh_external_labels_read=False));print(json.dumps(results),flush=True)

if __name__=='__main__':main()

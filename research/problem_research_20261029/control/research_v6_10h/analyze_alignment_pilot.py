"""Matched-checkpoint2x2 development interaction; pilot is not confirmation."""
from pathlib import Path
import json,datetime,numpy as np
import train_multiscale as base
from organization_diagnostics import evaluate
HERE=Path(__file__).resolve().parent

def main():
 out=HERE/'alignment_pilot_logs';protocol=out/'ANALYSIS_PROTOCOL.json'
 if not protocol.exists():
  base.save(protocol,dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='FROZEN_BEFORE_PILOT_OUTCOMES',checkpoints=[40,80,160],primary_pilot_readout='Compare all four cells at the same80and160epochs; preserve40epoch diagnostic',interaction='(error_none_native-error_learned_native)-(error_none_coarse-error_learned_coarse); positive favors native-specific alignment gain',resource_continuation='Continue full5fold if joint model at80or160 reducesG by>=5% with MSE<=1.05control, or reducesMSE by>=5% withG<=1.05control, relative to samearchitecture coarse-none. This is permissive resource prioritization, not significance or finalsuccess.',inference='8old developmentstorms only; all participated in design, no independent claim; primary frozen fresh-test practical gate remains unchanged',fresh_external_labels_read=False))
 if not all((out/f'COMPLETE_{i}.json').exists() for i in range(4)):
  print('PILOT_ANALYSIS_FROZEN_WAITING_FOR_COMPLETE_FITS',flush=True);return
 sources={('N' if n else 'C')+('h' if align=='learned' else '0'):HERE/'native_v1'/f'measure_native{n}_profile0_shuffle0_s2026110601_align{align}' for n,align in [(0,'none'),(0,'learned'),(1,'none'),(1,'learned')]}
 orig=base.old.rows(False);lookup={str(t):i for i,t in enumerate(orig['tie'])};evaluations={};predictions={};target=None
 for name,path in sources.items():
  with np.load(path/'OOF_fold0.npz') as z:
   ix=np.asarray([lookup[str(t)] for t in z['tie']]);d={k:v[ix] for k,v in orig.items()}
   if target is None:target=d
   else:np.testing.assert_array_equal(target['tie'],d['tie'])
   predictions[name]={str(ep):z[str(ep)].copy() for ep in [40,80,160]}
  evaluations[name]={}
  for ep in [40,80,160]:
   metrics=base.old.metrics(d,predictions[name][str(ep)]);org=evaluate(d,predictions[name][str(ep)]);native=json.loads((path/f'NATIVE_METRICS_e{ep}_fold0.json').read_text());evaluations[name][str(ep)]=dict(composition=metrics,organization=org,native=native)
 results=[];rng=np.random.default_rng(2026110623)
 for ep in [40,80,160]:
  ee={k:v[str(ep)] for k,v in evaluations.items()};stats={}
  for group,key in [('composition','radial_G'),('composition','cell_MSE'),('organization','radial_shape_MAE'),('organization','rain_conditional_MSE'),('native','pooled_native_NLL'),('native','pooled_native_Brier')]:
   maps={k:{r['storm']:r[key] for r in v[group]['perstorm'] if key in r} for k,v in ee.items()};storms=sorted(set.intersection(*[set(m) for m in maps.values()]));arrays={k:np.array([m[s] for s in storms]) for k,m in maps.items()};gain_coarse=arrays['C0']-arrays['Ch'];gain_native=arrays['N0']-arrays['Nh'];interaction=gain_native-gain_coarse;ix=rng.integers(0,len(storms),(20000,len(storms)))
   stats[key]=dict(storms=len(storms),cells={k:float(v.mean()) for k,v in arrays.items()},coarse_alignment_gain=float(gain_coarse.mean()),native_alignment_gain=float(gain_native.mean()),interaction=float(interaction.mean()),exploratory_interaction_CI95=np.quantile(interaction[ix].mean(1),[.025,.975]).tolist())
  g=stats['radial_G']['cells'];m=stats['cell_MSE']['cells'];continue_signal=(g['Nh']<=.95*g['C0'] and m['Nh']<=1.05*m['C0']) or (m['Nh']<=.95*m['C0'] and g['Nh']<=1.05*g['C0']);results.append(dict(epoch=ep,statistics=stats,continuation_signal=bool(continue_signal)))
 base.save(out/'PILOT_SUMMARY.json',dict(status='COMPLETE_EXPLORATORY8STORM_FACTORIAL',results=results,continue_full_folds=any(r['continuation_signal'] for r in results if r['epoch'] in [80,160]),evaluations=evaluations,fresh_external_labels_read=False))
 print(json.dumps(dict(continue_full_folds=any(r['continuation_signal'] for r in results if r['epoch'] in [80,160]),readouts=[dict(epoch=r['epoch'],G=r['statistics']['radial_G'],MSE=r['statistics']['cell_MSE'],native_NLL=r['statistics']['pooled_native_NLL']) for r in results])),flush=True)

if __name__=='__main__':main()

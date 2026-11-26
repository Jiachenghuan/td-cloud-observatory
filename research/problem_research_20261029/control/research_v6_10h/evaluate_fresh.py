"""One frozen external evaluation; no training/configuration selection here."""
from pathlib import Path
import json,datetime,numpy as np
import train_multiscale as b
import expanded_data as data
from organization_diagnostics import evaluate as organization
from secondary_structure import evaluate as secondary
HERE=Path(__file__).resolve().parent;OUT=HERE/'fresh_confirmation_v1';rng=np.random.default_rng(2026110627)

def compare(a,c):
 aa={v['storm']:v for v in a['composition']['perstorm']};cc={v['storm']:v for v in c['composition']['perstorm']};storms=sorted(aa);assert storms==sorted(cc);ix=rng.integers(0,len(storms),(50000,len(storms)));result={}
 for key in ['radial_G','cell_MSE','cell_MAE','soft_CE','radial_all4_MAE']:
  av=np.array([aa[s][key] for s in storms]);cv=np.array([cc[s][key] for s in storms]);delta=av-cv;result[key]=dict(candidate=float(av.mean()),comparator=float(cv.mean()),difference=float(delta.mean()),relative_reduction=float(1-av.mean()/cv.mean()),CI95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),candidate_wins=int((delta<0).sum()),storms=len(storms))
 for group in ['organization','secondary']:
  aa={v['storm']:v for v in a[group]['perstorm']};cc={v['storm']:v for v in c[group]['perstorm']};summary={}
  for key in a[group]['macro']:
   if not np.isscalar(a[group]['macro'][key]):continue
   ss=[s for s in storms if key in aa[s] and key in cc[s]];av=np.array([aa[s][key] for s in ss]);cv=np.array([cc[s][key] for s in ss]);delta=av-cv;ii=rng.integers(0,len(ss),(50000,len(ss)));summary[key]=dict(candidate=float(av.mean()),comparator=float(cv.mean()),difference=float(delta.mean()),relative_reduction=float(1-av.mean()/cv.mean()) if cv.mean()!=0 else None,CI95=np.quantile(delta[ii].mean(1),[.025,.975]).tolist(),storms=len(ss))
  result[group]=summary
 return result

def main():
 lock=HERE/'CONFIRMATION_LOCK.json';spec=json.loads(lock.read_text());manifest=json.loads(Path(spec['training_membership']).read_text());assert data.sha(spec['training_membership'])==spec['training_membership_sha256'];assert (HERE/'final_neural_logs/ALL_COMPLETE.json').exists();OUT.mkdir(exist_ok=True)
 predictions={};meta=None;receipts={}
 for name,r in spec['records'].items():
  folder=Path(r['path']);fp=folder/('FRESH_EXTERNAL_PREDICTIONS.npz' if r['kind']=='neural' else 'EXTERNAL_FEATURE_ONLY_PREDICTIONS.npz');rp=folder/('FINAL_PREDICTION_RECEIPT.json' if r['kind']=='neural' else 'EXTERNAL_PREDICTIONS_READY.json');receipt=json.loads(rp.read_text());digest=data.sha(fp)
  assert digest==receipt['prediction_sha256' if r['kind']=='neural' else 'aggregate_sha256']
  if r['kind']=='neural':assert receipt['lock_sha256']==data.sha(lock)
  else:assert receipt['root_membership_sha256']==spec['training_membership_sha256']
  with np.load(fp) as z:
   ids={k:z[k].copy() for k in ['storm','pass_id','tie','xy']};p=z['pred'].copy()
  assert np.isfinite(p).all() and p.min()>=0;np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
  if meta is None:meta=ids
  else:
   lookup={str(t):i for i,t in enumerate(ids['tie'])};order=np.array([lookup[str(t)] for t in meta['tie']]);p=p[order]
   for key in meta:np.testing.assert_array_equal(meta[key],ids[key][order])
  predictions[name]=p;receipts[name]=dict(prediction_sha256=digest,receipt_sha256=data.sha(rp))
 assert len(set(meta['storm']))==20 and len(set(meta['pass_id']))==34
 assert not(set(meta['storm'])&(set(manifest['original_development_storms'])|set(manifest['additional_training_storms'])))
 unseal=OUT/'UNSEAL_RECEIPT.json'
 if not unseal.exists():b.save(unseal,dict(status='ALL_FROZEN_PREDICTIONS_VERIFIED_BEFORE_REFERENCE_OPEN',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),lock_sha256=data.sha(lock),prediction_receipts=receipts,principal_candidate=spec['principal_candidate'],principal_comparator=spec['principal_comparator']))
 else:
  old=json.loads(unseal.read_text());assert old['lock_sha256']==data.sha(lock) and old['prediction_receipts']==receipts
 source=HERE.parents[1]/'execution/research_v6_10h';batch=json.loads((source/'READY_FINAL_STORMS.json').read_text());labels=[];labelmeta={k:[] for k in meta};label_sources={}
 for r in batch['rows']:
  if r['allocation']!='sealed_external_test':continue
  fp=source/r['sealed_label_file'];assert data.sha(fp)==r['sealed_label_sha256']
  with np.load(fp) as z:
   labels.append(z['Yclasses'].copy())
   for key in labelmeta:labelmeta[key].append(z[key].copy())
  label_sources[r['pass_id']]=r['sealed_label_sha256']
 labelmeta={k:np.concatenate(v) for k,v in labelmeta.items()};y=np.concatenate(labels);lookup={str(t):i for i,t in enumerate(labelmeta['tie'])};assert len(lookup)==len(y);order=np.array([lookup[str(t)] for t in meta['tie']]);y=y[order]
 for key in meta:np.testing.assert_array_equal(meta[key],labelmeta[key][order])
 np.testing.assert_allclose(y.sum(1),1,atol=1e-10);d=dict(**meta,Yclasses=y,Y=y[:,2]);evaluations={};all_predictions={}
 for name,r in spec['recipes'].items():
  p=sum(w*predictions[m] for m,w in zip(r['members'],r['weights']));all_predictions[name]=p;evaluations[name]=dict(composition=b.old.metrics(d,p),organization=organization(d,p),secondary=secondary(d,p))
 a=spec['principal_candidate'];c=spec['principal_comparator'];comparison=compare(evaluations[a],evaluations[c]);g=comparison['radial_G'];m=comparison['cell_MSE'];threshold=spec['confirmatory_gate'];gate=dict(relative_G=g['relative_reduction']>=threshold['relative_G_reduction_at_least'],absolute_G=-g['difference']>=threshold['absolute_G_reduction_at_least'],MSE=m['candidate']<=threshold['MSE_ratio_at_most']*m['comparator'],CI=g['CI95'][1]<0);gate['all']=all(gate.values())
 np.savez_compressed(OUT/'PREDICTIONS_AND_REFERENCE.npz',**all_predictions,**d)
 result=dict(status='COMPLETE_FIXED_FRESH_EXTERNAL_CONFIRMATION',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),lock_sha256=data.sha(lock),unseal_receipt_sha256=data.sha(unseal),training_storms=87,external_storms=20,external_passes=34,external_cells=len(y),principal_candidate=a,principal_comparator=c,principal_comparison=comparison,practical_gate=gate,evaluations=evaluations,source_label_hashes=label_sources,prediction_and_reference_sha256=data.sha(OUT/'PREDICTIONS_AND_REFERENCE.npz'),interpretation='The frozen principal comparison is evaluated here. The separately preregistered representation-family G contrasts are evaluated with Holm correction in MOTION_SECONDARY_RESULT.json. Other method rankings, organization/structure metrics and examples are descriptive. No selection from external scores.',primary_effect_gate_passed=gate['all'],submission_readiness_verified=False)
 b.save(OUT/'RESULT.json',result);print(json.dumps(dict(candidate=a,comparator=c,primary=comparison['radial_G'],MSE=comparison['cell_MSE'],gate=gate)),flush=True)

if __name__=='__main__':main()

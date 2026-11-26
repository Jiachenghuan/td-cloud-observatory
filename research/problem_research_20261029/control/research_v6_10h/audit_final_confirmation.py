"""Independent arithmetic audit; run only after the frozen evaluation finishes."""
from pathlib import Path
import json, hashlib, datetime
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'fresh_confirmation_v1'

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 r=read(OUT/'RESULT.json');s=read(OUT/'MOTION_SECONDARY_RESULT.json');lock=read(HERE/'CONFIRMATION_LOCK.json');mlock=read(HERE/'MOTION_SECONDARY_LOCK.json');unseal=read(OUT/'UNSEAL_RECEIPT.json')
 assert sha(HERE/'CONFIRMATION_LOCK.json')==r['lock_sha256']==mlock['primary_lock_sha256']
 assert sha(OUT/'PREDICTIONS_AND_REFERENCE.npz')==r['prediction_and_reference_sha256']
 assert lock['created_utc']<=unseal['created_utc'] and mlock['created_utc']<=unseal['created_utc']
 assert all(r[k]==lock[k] for k in ['principal_candidate','principal_comparator'])
 assert [{k:q[k] for k in ['name','candidate','comparator']} for q in s['contrasts']]==mlock['contrasts']
 recomputed={};worst=0.
 with np.load(OUT/'PREDICTIONS_AND_REFERENCE.npz') as z:
  y=np.asarray(z['Yclasses'],dtype=np.float64);storm=z['storm'];passes=z['pass_id'];xy=z['xy'];radius=np.sqrt(np.square(xy).sum(axis=1));ids=sorted(set(storm))
  assert len(ids)==20 and len(set(passes))==34 and len(set(z['tie']))==len(y)==24960
  membership=read(Path(lock['training_membership']));assert not (set(ids)&set(membership['original_development_storms']+membership['additional_training_storms']))
  groups=[(pid,np.flatnonzero(passes==pid)) for pid in sorted(set(passes))]
  for name,ev in r['evaluations'].items():
   p=np.asarray(z[name],dtype=np.float64);assert np.isfinite(p).all() and p.min()>=0;assert np.max(abs(p.sum(1)-1))<2e-6
   per={sid:[] for sid in ids}
   for pid,idx in groups:
    ring=[]
    for lo in range(0,500,100):
     ii=idx[(radius[idx]>=lo)&(radius[idx]<(lo+100) if lo<400 else radius[idx]<=500)]
     if len(ii)>=10:ring.append(np.abs((p[ii]-y[ii]).mean(axis=0))[[1,2]].mean())
    assert ring;per[storm[idx[0]]].append([np.mean(ring),np.square(p[idx]-y[idx]).mean()])
   values=np.array([np.mean(per[sid],axis=0) for sid in ids]);recomputed[name]=values;reported={q['storm']:q for q in ev['composition']['perstorm']}
   expected=np.array([[reported[sid]['radial_G'],reported[sid]['cell_MSE']] for sid in ids]);worst=max(worst,float(np.max(abs(values-expected))))
 assert worst<5e-7,('Independent float64 calculation disagrees',worst)
 a=r['principal_candidate'];b=r['principal_comparator'];delta=recomputed[a][:,0]-recomputed[b][:,0];ix=np.random.default_rng(2026110627).integers(0,20,(50000,20));ci=np.quantile(delta[ix].mean(axis=1),[.025,.975]);np.testing.assert_allclose(ci,r['principal_comparison']['radial_G']['CI95'],atol=1e-6,rtol=0)
 exact=[]
 for contrast in s['contrasts']:
  # Use the recorded per-storm deltas, independently enumerating sign sums
  # by a doubling recurrence rather than the evaluation's matrix method.
  def vals(n):return {q['storm']:q['radial_G'] for q in r['evaluations'][n]['composition']['perstorm']}
  av=vals(contrast['candidate']);bv=vals(contrast['comparator']);d=np.array([av[k]-bv[k] for k in ids]);sums=np.array([0.])
  for v in d:sums=np.concatenate([sums+v,sums-v])
  p=float(np.mean(abs(sums)>=abs(d.sum())-1e-12));assert p==contrast['paired_sign_permutation_p'];exact.append(p)
 adjusted=np.empty(len(exact));running=0.
 for rank,i in enumerate(np.argsort(exact)):
  running=max(running,min(1.,(len(exact)-rank)*exact[i]));adjusted[i]=running
 np.testing.assert_allclose(adjusted,[q['Holm_adjusted_p'] for q in s['contrasts']],atol=0,rtol=0)
 result=dict(status='PASS_INDEPENDENT_EXTERNAL_ARITHMETIC_AND_LOCK_AUDIT',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),recipes=len(recomputed),storms=20,passes=34,rows=len(y),maximum_float64_metric_difference=worst,primary_bootstrap_reproduced=True,all_registered_exact_sign_p_and_Holm_reproduced=True,registered_contrasts=len(exact),training_storm_disjoint=True,locks_precede_reference_open=True,prediction_archive_sha256=r['prediction_and_reference_sha256'])
 (OUT/'INDEPENDENT_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)

if __name__=='__main__':main()

"""Native-supervision tree control on the same twelve temporal infrared BTs."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,pickle,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import train_multiscale as base
from run_histogram_nb import build
from native_metrics import summarize
HERE=Path(__file__).resolve().parent

def sample(d):
 with np.load(HERE/'profile_queries_v1/DEV.npz') as z:np.testing.assert_array_equal(z['tie'],d['tie']);ids=z['native_id'].copy()
 rng=np.random.default_rng(2026110619);take=[];weights=[];total_native=0
 for pid in np.unique(d['pass_id']):
  ix=np.flatnonzero(d['pass_id']==pid);known=d['classes'][ix].reshape(-1)<4;flat=np.flatnonzero(known);native=ids[ix].reshape(-1)[known];order=np.argsort(native,kind='stable');native=native[order];flat=flat[order];starts=np.r_[0,np.flatnonzero(np.diff(native))+1];ends=np.r_[starts[1:],len(native)];n=len(starts);total_native+=n;sid=d['storm'][ix[0]];npass=len(set(d['pass_id'][d['storm']==sid]))
  for lo,hi in zip(starts,ends):
   selected=flat[rng.choice(np.arange(lo,hi),size=min(2,hi-lo),replace=False)];take.extend(ix[selected//64]*64+selected%64);weights.extend([1/(len(selected)*n*npass)]*len(selected))
 take=np.asarray(take);return take,np.asarray(weights),ids,total_native

def main():
 out=HERE/'native_hgb_v1';out.mkdir(exist_ok=True);plan=dict(status='FROZEN_BEFORE_FITS',input='Same12BT fourband/threetime features as histogramNB, derived from exact neural input arrays; no radar/mask feature',supervision='Native categorical labels, up to2 uniformly sampled query locations per unique footprint per pass, no class balancing; inverse selected-count weight per footprint plus pass/storm balance',sampling_seed=2026110619,parameters=dict(max_iter=300,learning_rate=.05,max_leaf_nodes=31,min_samples_leaf=100,l2_regularization=.1,early_stopping=False,max_bins=255),folds='Original40storm5fold',resources='CPU2threads; noGPU',comparison='A native-point tree control complements coarse-featureHGB and GPROF; no claim of exact reproduction of publishedRF algorithms',fresh_external_labels_read=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 d=build();selected,w,native,total=sample(d);X=d['X'].reshape(-1,12)[selected];Y=d['classes'].reshape(-1)[selected];folds=d['fold'][selected//64];original=base.old.rows(False);lookup={str(t):i for i,t in enumerate(original['tie'])};rows=np.asarray([lookup[str(t)] for t in d['tie']]);target={k:v[rows] for k,v in original.items()};pred=np.full((len(rows),4),np.nan);start=time.monotonic();native_rows=[]
 for fold in range(5):
  tr=folds!=fold;va=np.flatnonzero(d['fold']==fold);path=out/f'fold{fold}.npz'
  if path.exists():
   with np.load(path) as z:np.testing.assert_array_equal(z['tie'],d['tie'][va]);pred[va]=z['pred']
   native_rows.extend(json.loads(path.with_suffix('.json').read_text())['native_perpass']);continue
  base.old.core.GATE.check();model=HistGradientBoostingClassifier(**plan['parameters'],random_state=2026110601+fold);model.fit(X[tr],Y[tr],sample_weight=w[tr]/w[tr].mean());q=np.empty((len(va),64,4),np.float64)
  for j in range(0,len(va),512):q[j:j+512]=model.predict_proba(d['X'][va[j:j+512]].reshape(-1,12)).reshape(-1,64,4)
  pred[va]=q.mean(1);perpass=[]
  for pid in np.unique(d['pass_id'][va]):
   take=d['pass_id'][va]==pid;perpass.append(dict(pass_id=str(pid),storm=str(d['storm'][va][take][0]),**summarize(q[take],d['classes'][va][take],native[va][take])))
  native_rows.extend(perpass);np.savez_compressed(path,pred=pred[va],tie=d['tie'][va]);base.save(path.with_suffix('.json'),dict(status='COMPLETE',fold=fold,training_query_samples=int(tr.sum()),native_perpass=perpass,elapsed_seconds=time.monotonic()-start));(out/f'fold{fold}.pkl').write_bytes(pickle.dumps(model));print('NATIVE_HGB_FOLD_COMPLETE',fold,round(time.monotonic()-start,1),flush=True)
 result=base.old.metrics(target,pred);np.savez_compressed(out/'OOF.npz',pred=pred,**{k:d[k] for k in ['storm','pass_id','tie','xy','fold']});base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',**result,native_perpass=native_rows,sampled_queries=len(selected),total_native_footprints=total,wall_seconds=time.monotonic()-start,fresh_external_labels_read=False));print(json.dumps(result['macro']),flush=True)

if __name__=='__main__':main()

"""Fold-local physical profile subtypes, intensity-only and random controls."""
import os
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import json,sys,time
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'research/auto_research'))
from persistent_coordinator_disk_guard_v1 import PersistentDiskGate
GATE=PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json')
K=[1,4,4,2];OFF=np.cumsum([0]+K)

def main():
 GATE.check();out=HERE/'subtype_targets_v1';out.mkdir(exist_ok=True)
 plan=dict(class_order=[0,1,2,4],subtypes_per_class=K,total=sum(K),fit='Within each outer training fold only; up to 800 unique native footprints per training storm/class; storm-balanced fitting weights',representations=['profile7','surface1','random'],input_to_retrieval='Infrared only; subtype labels are additional training supervision',main_targets='Original four fractions unchanged',seed=2026110608,selection='Main composition development G only',retrospective_access=False)
 (out/'PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
 with np.load(HERE/'profile_queries_v1/DEV.npz') as z:d={k:z[k].copy() for k in z.files}
 rows=len(d['tie']);q=d['profiles'];v=d['valid'];cl=d['classes'];count=v.sum(1);valid=count>=52
 passids=np.unique(d['pass_id']);pcode=np.searchsorted(passids,d['pass_id']);key=pcode[:,None].astype(np.int64)*1000000+d['native_id'];assert d['native_id'].max()<1000000
 records=[]
 with threadpool_limits(limits=3):
  for fold in range(5):
   tr=d['fold']!=fold;rng=np.random.default_rng(2026110608+fold)
   for kind in ['profile7','surface1','random']:
    dst=out/f'{kind}_fold{fold}.npz'
    if dst.exists():continue
    subtype=np.full(v.shape,-1,np.int16);centers=[];fit_records=[]
    for c,k in enumerate(K):
     known=v&(cl==c);allidx=np.flatnonzero(known.ravel())
     if k==1:subtype.ravel()[allidx]=OFF[c];centers.append([]);continue
     if kind=='random':
      unique,inverse=np.unique(key.ravel()[allidx],return_inverse=True);assignment=rng.integers(k,size=len(unique));subtype.ravel()[allidx]=OFF[c]+assignment[inverse];centers.append([]);continue
     samples=[];weights=[]
     for storm in np.unique(d['storm'][tr]):
      rr=np.flatnonzero(tr&(d['storm']==storm));ix=np.flatnonzero(known[rr].ravel());row=rr[ix//64];col=ix%64
      if len(ix)==0:continue
      _,first=np.unique(key[row,col],return_index=True);first=rng.choice(first,size=min(800,len(first)),replace=False);a=q[row[first],col[first]].astype(np.float32)
      if kind=='surface1':a=a[:,:1]
      samples.append(a);weights.append(np.full(len(a),1/len(a)))
     x=np.concatenate(samples);w=np.concatenate(weights);w/=w.mean()
     km=MiniBatchKMeans(n_clusters=k,random_state=2026110608+fold,n_init=3,batch_size=2048,max_iter=100,reassignment_ratio=.01).fit(x,sample_weight=w)
     centers.append(km.cluster_centers_.tolist());fit_records.append(dict(original_class=c,unique_training_examples=len(x),training_storms=len(samples)))
     for start in range(0,len(allidx),65536):
      ix=allidx[start:start+65536];a=q.reshape(-1,7)[ix].astype(np.float32)
      if kind=='surface1':a=a[:,:1]
      subtype.ravel()[ix]=OFF[c]+km.predict(a)
    y=np.zeros((rows,sum(K)),np.float32)
    for k in range(sum(K)):y[:,k]=np.divide((subtype==k).sum(1),count,out=np.zeros(rows),where=count>0)
    np.testing.assert_allclose(y[valid].sum(1),1,atol=2e-6)
    GATE.check();np.savez_compressed(dst,Ysub=y,valid=valid,tie=d['tie'],pass_id=d['pass_id'],storm=d['storm'],fold=d['fold'])
    record=dict(kind=kind,outer_fold=fold,centers=centers,fit_records=fit_records,training_storms=sorted(np.unique(d['storm'][tr]).tolist()),heldout_storms=sorted(np.unique(d['storm'][~tr]).tolist()),valid_rows=int(valid.sum()))
    dst.with_suffix('.json').write_text(json.dumps(record,indent=2),encoding='utf8');records.append(record)
    print('SUBTYPE_COMPLETE',kind,fold,flush=True)
 (out/'RESULT.json').write_text(json.dumps(dict(status='COMPLETE',configurations=3,folds=5,valid_rows=int(valid.sum()),labels_per_model=sum(K),retrospective_read=False),indent=2),encoding='utf8')

if __name__=='__main__':main()

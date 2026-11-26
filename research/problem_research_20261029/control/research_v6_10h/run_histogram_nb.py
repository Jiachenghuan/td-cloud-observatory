"""Literature-motivated probabilistic IR rain-type baseline, not an exact reproduction."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,numpy as np
import train_multiscale as base
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent
sys.path.insert(0,str(BASE/'literature/research_v6_10h'))
from native_supervision_reference import WeightedHistogramNB

def build():
 out=HERE/'histogram_nb_v1';out.mkdir(exist_ok=True);dest=out/'QUERY_INPUTS.npz'
 if dest.exists():
  with np.load(dest) as z:return {k:z[k].copy() for k in z.files}
 with np.load(HERE/'profile_queries_v1/DEV.npz') as z:d={k:z[k].copy() for k in ['classes','native_id','storm','pass_id','tie','xy','fold']}
 X=np.zeros((len(d['tie']),64,12),np.float32);W=np.zeros(d['classes'].shape,np.float32);records=[]
 for pid in np.unique(d['pass_id']):
  ix=np.flatnonzero(d['pass_id']==pid)
  with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/passes'/f'{pid}.npz') as z:x=z['time'][:,:520,:520].astype(np.float32)
  raw=[]
  for t in range(3):
   t13=x[4*t]*30+235;t08=x[4*t+1]*20+t13;t15=t13-x[4*t+2]*5;t10=t08-x[12+t]*20;m3=x[4*t+3]>.999;m4=x[15+t]>.999
   raw.extend([np.where(m3,t08,np.nan),np.where(m4,t10,np.nan),np.where(m3,t13,np.nan),np.where(m3,t15,np.nan)])
  raw=np.stack(raw).reshape(12,65,8,65,8).transpose(1,3,2,4,0).reshape(4225,64,12);cells=((d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32).astype(int);X[ix]=raw[cells]
  known=d['classes'][ix]<4;ids,counts=np.unique(d['native_id'][ix][known],return_counts=True);weights=np.zeros(known.shape,np.float32);weights[known]=1/counts[np.searchsorted(ids,d['native_id'][ix][known])];W[ix]=weights
  records.append(dict(pass_id=str(pid),native_footprints=len(ids),known_queries=int(known.sum())))
 d.pop('native_id');d.update(X=X,W=W);base.old.core.GATE.check();np.savez_compressed(dest,**d);base.save(out/'INPUT_RECEIPT.json',dict(status='COMPLETE_SAME_NORMALIZED_IR_INVERTED_TO_BT',records=records,channels='B08,B10,B13,B15 at three fixed times; missing channels marginalized',source='Same quantized v5 normalized IR arrays used by neural models',fresh_external_labels_read=False));return d

def main():
 d=build();out=HERE/'histogram_nb_v1';plan=dict(status='FROZEN_BEFORE_FITS',source='Grams2016 probability factorization motivation; adapted rawIR input, own four classes, native reference weights. Not a reproduction of its cloud products/daytime/MRMS categories.',reference='https://doi.org/10.1175/JHM-D-16-0058.1',bins=10,alpha=.5,models=['current4BT','temporal12BT'],weighting='One total unit per native footprint within pass; normalize each pass and eachstorm, then rescale total weight to training native count',folds='Original40storm5fold',calibration='None,temperature1',caveat='Conditional-independence model; temporal predictors remain correlated. This is an interpretable domain baseline, not the strongest benchmark.',fresh_external_labels_read=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 original=base.old.rows(False);lookup={str(t):i for i,t in enumerate(original['tie'])};indices=np.asarray([lookup[str(t)] for t in d['tie']]);target={k:v[indices] for k,v in original.items()}
 for name,channels in [('current4BT',list(range(8,12))),('temporal12BT',list(range(12)))]:
  folder=out/name;folder.mkdir(exist_ok=True);pred=np.full((len(d['tie']),4),np.nan);native=[];start=time.monotonic()
  for fold in range(5):
   tr=np.flatnonzero(d['fold']!=fold);va=np.flatnonzero(d['fold']==fold);path=folder/f'fold{fold}.npz'
   if path.exists():
    with np.load(path) as z:np.testing.assert_array_equal(z['tie'],d['tie'][va]);pred[va]=z['pred']
    native.extend(json.loads(path.with_suffix('.json').read_text())['native_perpass']);continue
   ww=d['W'][tr].copy();pids=d['pass_id'][tr];storms=d['storm'][tr];total_native=ww.sum();nstorm=len(set(storms))
   for pid in np.unique(pids):
    take=pids==pid;sid=storms[take][0];passes=len(set(pids[storms==sid]));ww[take]/=ww[take].sum()*passes
   ww*=total_native/nstorm;xx=d['X'][tr][:,:,channels];yy=d['classes'][tr];known=yy<4
   model=WeightedHistogramNB(n_bins=10,alpha=.5).fit(xx[known],yy[known],ww[known]);del xx,ww;v=d['X'][va][:,:,channels];q=np.empty((len(va),64,4),np.float64)
   for j in range(0,len(va),512):q[j:j+512]=model.predict_proba(v[j:j+512].reshape(-1,len(channels))).reshape(-1,64,4)
   pred[va]=q.mean(1);perpass=[]
   for pid in np.unique(d['pass_id'][va]):
    take=d['pass_id'][va]==pid;labels=d['classes'][va][take];weights=d['W'][va][take];known=labels<4;pr=q[take][known];lab=labels[known];w=weights[known];onehot=np.eye(4)[lab]
    perpass.append(dict(pass_id=str(pid),storm=str(d['storm'][va][take][0]),NLL=float((-np.log(pr[np.arange(len(lab)),lab].clip(1e-7))*w).sum()/w.sum()),Brier=float((((pr-onehot)**2).sum(1)*w).sum()/w.sum())))
   native.extend(perpass);np.savez_compressed(path,pred=pred[va],tie=d['tie'][va]);base.save(path.with_suffix('.json'),dict(status='COMPLETE',fold=fold,native_perpass=perpass,training_native_effective_count=float(total_native),log_prior=model.log_prior.tolist(),edges=[e.tolist() for e in model.edges],log_tables=[v.tolist() for v in model.tables]));print('HISTOGRAM_NB_FOLD',name,fold,flush=True)
  result=base.old.metrics(target,pred);np.savez_compressed(folder/'OOF.npz',pred=pred,**{k:d[k] for k in ['storm','pass_id','tie','xy','fold']});base.save(folder/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',**result,native_perpass=native,wall_seconds=time.monotonic()-start,fresh_external_labels_read=False));print(json.dumps(dict(model=name,macro=result['macro'])),flush=True)

if __name__=='__main__':main()

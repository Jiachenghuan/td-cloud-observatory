"""Secondary domain diagnostics, fixed before accessing any fresh external labels."""
from pathlib import Path
import json,datetime
import numpy as np
import train_multiscale as base
HERE=Path(__file__).resolve().parent;old=base.old

PROTOCOL=dict(primary_unchanged='Original stratiform/convective radial G and four-class MSE guardrail',secondary=['Mean-removed radial shape MAE for stratiform/convective fractions','Inner0-200km minus outer200-400km fraction contrast MAE','Rain-mass-weighted conditional three-rain-type MSE and per-type MAE','Radial shape skill relative to collapsing the same predictions to one constant per pass'],minimum_support='At least10 eligible cells per ring/zone; only common observed reference support',aggregation='Pass average within storm, then equal storm average; paired storm bootstrap for method differences',interpretation='Spatial organization on observed support, not full-circle verification or a demonstrated genesis/intensity forecast',motivation=[dict(title='Wang et al.2020, developing/nondeveloping WNP disturbances',url='https://doi.org/10.2151/jmsj.2020-056',connection='Separate0-200km and200-400km convective/stratiform organization has physical relevance to disturbance evolution'),dict(title='Schumacher and Funk2023, convective-stratiform regimes',url='https://doi.org/10.1029/2023GL102786',connection='Warm-topped, cold-topped convection and stratiform area composition identify different precipitation regimes; rainfall amount alone is insufficient'),dict(title='Houze2010, Clouds in Tropical Cyclones',url='https://doi.org/10.1175/2009MWR2989a.1',connection='Convective and stratiform cloud structures occupy different dynamical/radial environments')],fresh_external_labels_read=False)

def freeze():
 path=HERE/'ORGANIZATION_ANALYSIS_PROTOCOL.json'
 if not path.exists():base.save(path,dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**PROTOCOL))
 else:
  existing=json.loads(path.read_text());assert all(existing[k]==v for k,v in PROTOCOL.items())

def evaluate(d,p):
 r=np.hypot(d['xy'][:,0],d['xy'][:,1]);passes=[]
 for pid in np.unique(d['pass_id']):
  ix=np.flatnonzero(d['pass_id']==pid);y=d['Yclasses'][ix];pp=p[ix];rr=r[ix];q=1-y[:,0];pr=np.maximum(1-pp[:,0],1e-7)
  rec=dict(pass_id=str(pid),storm=str(d['storm'][ix[0]]),rows=len(ix));rings=[]
  for lo in range(0,500,100):
   m=(rr>=lo)&((rr<lo+100) if lo<400 else rr<=500)
   if m.sum()>=10:rings.append((y[m].mean(0),pp[m].mean(0)))
  yy=np.asarray([z[0] for z in rings]);pred=np.asarray([z[1] for z in rings]);err=pred-yy;centered=err-err.mean(0)
  rec['radial_shape_MAE']=float(np.abs(centered[:,[1,2]]).mean());rec['radial_shape_class_MAE']=np.abs(centered).mean(0).tolist()
  null=float(np.abs((yy-yy.mean(0))[:,[1,2]]).mean());rec['constant_prediction_shape_MAE']=null
  rec['shape_improvement_over_constant']=null-rec['radial_shape_MAE']
  inner=rr<200;outer=(rr>=200)&(rr<400)
  if inner.sum()>=10 and outer.sum()>=10:
   yt=y[inner].mean(0)-y[outer].mean(0);pt=pp[inner].mean(0)-pp[outer].mean(0)
   rec.update(inner_outer_true=yt.tolist(),inner_outer_pred=pt.tolist(),inner_outer_class_MAE=np.abs(yt-pt).tolist(),inner_outer_G=float(np.abs(yt-pt)[[1,2]].mean()))
  if q.sum()>1e-8:
   cy=np.divide(y[:,1:],q[:,None],out=np.zeros_like(y[:,1:]),where=q[:,None]>0);cp=pp[:,1:]/pr[:,None];e=cp-cy
   rec['rain_conditional_MSE']=float((np.mean(e**2,1)*q).sum()/q.sum());rec['rain_conditional_class_MAE']=((np.abs(e)*q[:,None]).sum(0)/q.sum()).tolist()
  passes.append(rec)
 scalar=['radial_shape_MAE','constant_prediction_shape_MAE','shape_improvement_over_constant','inner_outer_G','rain_conditional_MSE'];vector=['radial_shape_class_MAE','inner_outer_class_MAE','rain_conditional_class_MAE','inner_outer_true','inner_outer_pred'];storms=[]
 for sid in np.unique(d['storm']):
  rows=[v for v in passes if v['storm']==sid];v=dict(storm=str(sid),passes=len(rows))
  for k in scalar+vector:
   values=[z[k] for z in rows if k in z]
   if values:v[k]=float(np.mean(values)) if k in scalar else np.mean(values,axis=0).tolist()
  storms.append(v)
 macro={k:float(np.mean([v[k] for v in storms if k in v])) for k in scalar};macro.update({k:np.mean([v[k] for v in storms if k in v],axis=0).tolist() for k in vector})
 return dict(macro=macro,perstorm=storms,perpass=passes)

def main():
 freeze();d0=old.rows(False);lookup={str(k):i for i,k in enumerate(d0['tie'])};results=[]
 for folder in ['multiscale_v1','profile_v1','gprof_v1','measure_v1','parallax_v1','subtypes_v1']:
  for path in sorted((HERE/folder).glob('*/RESULT.json')):
   out=path.parent;result=json.loads(path.read_text());predfile=out/'OOF.npz'
   if not predfile.exists():continue
   with np.load(predfile) as z:
    indices=np.asarray([lookup[str(t)] for t in z['tie']]);p=z[str(result['selected_epoch'])].copy()
   d={k:v[indices] for k,v in d0.items()};report=evaluate(d,p);base.save(out/'ORGANIZATION_DIAGNOSTICS.json',dict(status='COMPLETE_DEVELOPMENT_DIAGNOSTICS',selected_epoch=result['selected_epoch'],**report,fresh_external_labels_read=False))
   results.append(dict(model=str(out.relative_to(HERE)),epoch=result['selected_epoch'],radial_G=result['best_macro']['radial_G'],cell_MSE=result['best_macro']['cell_MSE'],**report['macro']))
 base.save(HERE/'DEVELOPMENT_ORGANIZATION_TABLE.json',dict(status='COMPLETE_CURRENT_RESULTS',models=sorted(results,key=lambda x:x['radial_G']),fresh_external_labels_read=False))
 print(json.dumps(sorted(results,key=lambda x:x['radial_G'])[:5]),flush=True)

if __name__=='__main__':main()

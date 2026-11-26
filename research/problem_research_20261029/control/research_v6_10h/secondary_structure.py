"""Untrained spatial partitions, defined before fresh reference access."""
import numpy as np

PROTOCOL=dict(status='FIXED_BEFORE_FRESH_REFERENCE_ACCESS',metrics=['50km annular composition error','100km annular error with50km shifted boundaries','Four fixed Cartesian quadrants composition error','Mixed-cell fourclassMSE'],support='Original eligible16km cells only, at least10cells per spatial partition; pass then storm equal aggregation.',classes='Annular/quadrant errors report all4 classes and stratiform/convective mean; mixed cell means at least2true classfractions>=.1.',interpretation='Secondary descriptive transfer to spatial summaries not directly used by100km training loss; not independent outcomes for multiple confirmatory claims.',fresh_external_labels_read=False)

def evaluate(d,p):
 records=[];r=np.hypot(*d['xy'].T)
 for pid in np.unique(d['pass_id']):
  ix=np.flatnonzero(d['pass_id']==pid);rr=r[ix];xy=d['xy'][ix];yy=d['Yclasses'][ix];pp=p[ix];rec=dict(pass_id=str(pid),storm=str(d['storm'][ix[0]]))
  masks={'annular50':[(rr>=lo)&((rr<lo+50) if lo<450 else rr<=500) for lo in range(0,500,50)],'shifted100':[(rr>=lo)&(rr<lo+100) for lo in range(50,450,100)],'quadrants':[(xy[:,0]>=0 if a else xy[:,0]<0)&(xy[:,1]>=0 if b else xy[:,1]<0) for a in [0,1] for b in [0,1]]}
  for kind,mm in masks.items():
   errors=[np.abs(pp[m].mean(0)-yy[m].mean(0)) for m in mm if m.sum()>=10]
   if errors:
    e=np.mean(errors,0);rec[kind+'_G']=float(e[[1,2]].mean());rec[kind+'_all4']=float(e.mean());rec[kind+'_partitions']=len(errors)
  mixed=(yy>=.1).sum(1)>=2
  if mixed.any():rec['mixed_cell_MSE']=float(np.mean((pp[mixed]-yy[mixed])**2));rec['mixed_cells']=int(mixed.sum())
  records.append(rec)
 keys=[k for k in records[0] if k.endswith('_G') or k.endswith('_all4')]+['mixed_cell_MSE'];storms=[]
 for sid in np.unique(d['storm']):
  rows=[v for v in records if v['storm']==sid];rec=dict(storm=str(sid))
  for key in keys:
   vv=[v[key] for v in rows if key in v]
   if vv:rec[key]=float(np.mean(vv))
  storms.append(rec)
 return dict(perpass=records,perstorm=storms,macro={key:float(np.mean([v[key] for v in storms if key in v])) for key in keys})

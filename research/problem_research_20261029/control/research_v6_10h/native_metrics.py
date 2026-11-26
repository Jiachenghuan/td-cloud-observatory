"""Observed-footprint diagnostics; pooled query probabilities are not2km truth."""
import numpy as np

def summarize(prob,classes,native_id):
 known=classes<4;p=prob[known].astype(np.float64);y=classes[known];ids=native_id[known]
 unique,first,inverse,count=np.unique(ids,return_index=True,return_inverse=True,return_counts=True);labels=y[first];assert np.array_equal(labels[inverse],y)
 pooled=np.zeros((len(unique),4),np.float64);np.add.at(pooled,inverse,p);pooled/=count[:,None];onehot=np.eye(4)[labels]
 nll=-np.log(pooled[np.arange(len(unique)),labels].clip(1e-7));brier=((pooled-onehot)**2).sum(1)
 point=-np.log(p[np.arange(len(y)),y].clip(1e-7));weighted_point=float((point/count[inverse]).sum()/len(unique))
 return dict(native_footprints=len(unique),known_queries=len(y),pooled_native_NLL=float(nll.mean()),pooled_native_Brier=float(brier.mean()),native_weighted_query_NLL=weighted_point,Jensen_gap=weighted_point-float(nll.mean()))

def evaluate_model(net,s,ids,queries):
 import torch
 rows=[];net.eval()
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  for i in ids:
   x=s['_Xgpu'][i:i+1].float() if '_Xgpu' in s else torch.tensor(s['X'][i:i+1].astype(np.float32),device='cuda');fine=net(x,True)[1][0].cpu().numpy()
   lookup=fine.reshape(4,65,8,65,8).transpose(1,3,2,4,0).reshape(4225,64,4);ix=np.flatnonzero(s['row_scene']==i);p=lookup[s['row_cell'][ix]]
   rows.append(dict(storm=str(s['storm'][i]),pass_id=str(s['pass_id'][i]),**summarize(p,queries['classes'][ix],queries['native_id'][ix])))
 keys=['pooled_native_NLL','pooled_native_Brier','native_weighted_query_NLL','Jensen_gap'];storms=[]
 for storm in sorted({r['storm'] for r in rows}):
  rr=[r for r in rows if r['storm']==storm];storms.append(dict(storm=storm,**{k:float(np.mean([r[k] for r in rr])) for k in keys}))
 return dict(macro={k:float(np.mean([r[k] for r in storms])) for k in keys},perstorm=storms,perpass=rows,interpretation='Average class probabilities over matched queries of each distinct native footprint, then score its reference category; pass then storm averaging; not independent2km ground truth')

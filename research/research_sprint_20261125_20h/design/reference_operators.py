"""NumPy reference for support aggregation and footprint losses, independent of Torch."""
import numpy as np
from evaluation_core import canonical_probability

def logsumexp(x,axis):
    m=np.max(x,axis=axis,keepdims=True)
    return np.squeeze(m+np.log(np.exp(x-m).sum(axis=axis,keepdims=True)),axis=axis)

def fine_to_queries(fine,xy):
    """Exact4km -> repeated2km values ->64queries per eligible16km cell."""
    fine=np.asarray(fine)
    if fine.shape!=(4,260,260):raise ValueError('Expected fine_prob(4,260,260)')
    field=canonical_probability(np.moveaxis(fine,0,-1))
    field=np.moveaxis(field,-1,0).repeat(2,axis=1).repeat(2,axis=2)
    cells=field.reshape(4,65,8,65,8).transpose(1,3,2,4,0).reshape(4225,64,4)
    xy=np.asarray(xy)
    flat=((xy[:,1]//16+32)*65+xy[:,0]//16+32).astype(int)
    if (flat<0).any() or (flat>=4225).any():raise ValueError('Coordinates outside grid')
    return cells[flat]

def footprint_structure(classes,native_id):
    classes=np.asarray(classes);native_id=np.asarray(native_id)
    known=(classes<4)&(classes>=0)
    if np.any(native_id[known]<0):raise ValueError('Known query lacks footprintID')
    ids,first,inv,count=np.unique(native_id[known],return_index=True,return_inverse=True,return_counts=True)
    if not len(ids):raise ValueError('No native footprints')
    y=classes[known].astype(int);label=y[first]
    if not np.array_equal(label[inv],y):raise ValueError('One footprintID has inconsistent classes')
    return known,ids,inv,count,y,label

def losses_from_logqueries(logq,classes,native_id,xy):
    """Exact finite-logit reference for the six per-pass training objectives."""
    logq=np.asarray(logq,dtype=np.float64);classes=np.asarray(classes)
    if logq.shape!=(*classes.shape,4) or classes.shape[1]!=64:raise ValueError('Invalid query shape')
    np.testing.assert_allclose(logsumexp(logq,2),0,rtol=0,atol=2e-5)
    known,ids,inv,count,y,label=footprint_structure(classes,native_id);n=known.sum(1)
    if (n<52).any():raise ValueError('Only originaleligible cells allowed')
    truth=np.stack([(classes==k).sum(1)/n for k in range(4)],1)
    full_log=logsumexp(logq,1)-np.log(64)
    obs_log=logsumexp(np.where(known[...,None],logq,-np.inf),1)-np.log(n)[:,None]
    c_full=float(-(truth*full_log).sum(1).mean());c_obs=float(-(truth*obs_log).sum(1).mean())
    lp=logq[known][np.arange(len(y)),y];maxes=np.full(len(ids),-np.inf);np.maximum.at(maxes,inv,lp)
    totals=np.zeros(len(ids));np.add.at(totals,inv,np.exp(lp-maxes[inv]));meanlog=np.zeros(len(ids));np.add.at(meanlog,inv,lp);meanlog/=count
    pooled=-float(np.mean(maxes+np.log(totals)-np.log(count)));point=-float(meanlog.mean())
    radius=np.linalg.norm(xy,axis=1);ring=[];obs=np.exp(obs_log)
    for j in range(5):
        take=(radius>=100*j)&((radius<=500) if j==4 else (radius<100*(j+1)))
        if take.sum()>=10:ring.append(float(np.abs(obs[take,1:3].mean(0)-truth[take,1:3].mean(0)).mean()))
    r=float(np.mean(ring)) if ring else 0.
    return dict(B0=c_full,S=c_obs,P=c_obs+point,F=c_obs+pooled,O=c_obs+pooled+r,L=c_full+r,
                C_full=c_full,C_obs=c_obs,N_point=point,N_pool=pooled,R_obs=r,Jensen_gap=point-pooled,
                native_footprints=len(ids),queries=int(known.sum()))

def evaluate_queries(prob,classes,native_id):
    """Support means and observed-footprint diagnostics from label-free saved probabilities."""
    prob=canonical_probability(prob);classes=np.asarray(classes)
    known,ids,inv,count,y,label=footprint_structure(classes,native_id);n=known.sum(1)
    if (n<52).any():raise ValueError('Insufficient retained support')
    full=prob.mean(1);observed=(prob*known[...,None]).sum(1)/n[:,None]
    point=prob[known];pooled=np.zeros((len(ids),4));np.add.at(pooled,inv,point);pooled/=count[:,None]
    py=point[np.arange(len(y)),y];pool_y=pooled[np.arange(len(ids)),label]
    point_nll=np.zeros(len(ids));np.add.at(point_nll,inv,-np.log(np.maximum(py,1e-7)));point_nll/=count
    pooled_nll=-np.log(np.maximum(pool_y,1e-7));truth=np.eye(4)[label]
    sum_y=np.zeros(len(ids));np.add.at(sum_y,inv,py);positive=sum_y>0
    responsibility=np.divide(py,sum_y[inv],out=np.zeros_like(py),where=sum_y[inv]>0)
    r2=np.zeros(len(ids));np.add.at(r2,inv,responsibility**2)
    effective=np.divide(1,r2*count,out=np.full(len(ids),np.nan),where=r2>0)
    gap=None
    if (py>0).all():
        raw=np.zeros(len(ids));np.add.at(raw,inv,-np.log(py));raw/=count
        gap=float(np.mean(raw+np.log(pool_y)))
    diagnostic=dict(native_footprints=len(ids),known_queries=int(known.sum()),
                    pooled_native_NLL_clip1e7=float(pooled_nll.mean()),point_native_NLL_clip1e7=float(point_nll.mean()),
                    clipped_NLL_difference=float((point_nll-pooled_nll).mean()),unclipped_Jensen_gap=gap,
                    native_Brier=float(np.square(pooled-truth).sum(1).mean()),
                    mean_effective_query_fraction=float(np.mean(effective[positive])) if positive.any() else None,
                    zero_target_probability_queries=int((py==0).sum()),zero_target_probability_groups=int((~positive).sum()),
                    target_probability_below_1e7_fraction=float((py<1e-7).mean()),
                    interpretation='Clipped NLL difference is not guaranteed to obey Jensen; exact finite-logit training Jensen gap is a separate quantity. Effective-query fraction diagnoses concentration, not independent2km truth.')
    return full,observed,diagnostic

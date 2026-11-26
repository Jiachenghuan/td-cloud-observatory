"""Independent, storm-weighted final-round metrics and preregistered statistics."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import hashlib, json
import numpy as np

CLASSES = [0, 1, 2, 4]
MECHANISM_PAIRS = [('D','C'), ('E','D'), ('E','C'), ('I','C'), ('E','I')]

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf8'))

def canonical_probability(p, with_receipt=False):
    p = np.asarray(p, dtype=np.float64)
    if p.shape[-1] != 4 or not np.isfinite(p).all(): raise ValueError('Invalid class probabilities')
    if p.min() < -1e-7 or p.max() > 1+1e-7: raise ValueError('Probability outside rounding tolerance')
    if not np.allclose(p.sum(-1), 1, rtol=0, atol=2e-5): raise ValueError('Invalid simplex')
    q = np.maximum(p, 0); q = q / q.sum(-1, keepdims=True)
    if with_receipt:
        return q,dict(policy='Clip only negative rounding within1e-7 and normalize classsum within2e-5; no fitted calibration',
                      max_input_sum_error=float(np.max(np.abs(p.sum(-1)-1))),max_absolute_adjustment=float(np.max(np.abs(q-p))),
                      input_min=float(p.min()),input_max=float(p.max()))
    return q

def validate_reference(d):
    y=np.asarray(d['Yclasses']); n=len(y)
    if y.shape!=(n,4) or not np.isfinite(y).all() or y.min()<0 or y.max()>1: raise ValueError('Invalid reference')
    np.testing.assert_allclose(y.sum(1),1,rtol=0,atol=1e-7)
    for key in ['storm','pass_id','tie','xy']:
        if len(d[key])!=n: raise ValueError('Reference identity length: '+key)
    if d['xy'].shape!=(n,2) or len(np.unique(d['tie']))!=n: raise ValueError('Duplicate identities or bad coordinates')
    for pid in np.unique(d['pass_id']):
        if len(np.unique(d['storm'][d['pass_id']==pid]))!=1: raise ValueError('One pass spans multiple storms')

def align_prediction(z, d, key='pred_full'):
    for name in ['storm','pass_id','tie']:
        if name not in z: raise ValueError('Missing prediction identity: '+name)
        np.testing.assert_array_equal(z[name],d[name])
    if 'xy' in z: np.testing.assert_array_equal(z['xy'],d['xy'])
    p=canonical_probability(z[key])
    if p.shape!=d['Yclasses'].shape: raise ValueError('Prediction shape mismatch')
    return p

def evaluate(d, p, canonical=True, perpass=False):
    """Cells -> pass -> storm. Rings and classes1/2 have equal weights."""
    validate_reference(d)
    p=canonical_probability(p) if canonical else np.asarray(p,dtype=np.float64)
    if p.shape!=d['Yclasses'].shape: raise ValueError('Prediction shape mismatch')
    y=np.asarray(d['Yclasses'],dtype=np.float64); radius=np.linalg.norm(d['xy'],axis=1); passes=[]
    for pid in np.unique(d['pass_id']):
        ix=np.flatnonzero(d['pass_id']==pid); delta=p[ix]-y[ix]
        out=dict(pass_id=str(pid),storm=str(d['storm'][ix[0]]),cells=len(ix),
                 cell_MSE=float(np.square(delta).mean()),cell_MAE=float(np.abs(delta).mean()),
                 soft_CE=float(-(y[ix]*np.log(np.clip(p[ix],1e-7,1))).sum(1).mean()),
                 class_MSE=np.square(delta).mean(0).tolist(),class_MAE=np.abs(delta).mean(0).tolist())
        pp=[]; yy=[]; ringids=[]
        for ring in range(5):
            upper=(radius[ix]<=500) if ring==4 else (radius[ix]<100*(ring+1))
            take=ix[(radius[ix]>=100*ring)&upper]
            if len(take)>=10:
                pp.append(p[take].mean(0)); yy.append(y[take].mean(0)); ringids.append(ring)
        if not pp: raise ValueError('Pass has no eligible radial ring: '+str(pid))
        pp,yy=np.asarray(pp),np.asarray(yy); err=np.abs(pp-yy)
        out.update(radial_G=float(err[:,1:3].mean()),radial_all4_MAE=float(err.mean()),
                   radial_class_MAE=err.mean(0).tolist(),valid_rings=ringids,
                   radial_amplitude_error=float(np.abs(pp[:,1:3].mean(0)-yy[:,1:3].mean(0)).mean()))
        if len(pp)>=2:
            out['centered_radial_shape_error']=float(np.abs((pp[:,1:3]-pp[:,1:3].mean(0))-(yy[:,1:3]-yy[:,1:3].mean(0))).mean())
        passes.append(out)
    keys=['cell_MSE','cell_MAE','soft_CE','class_MSE','class_MAE','radial_G','radial_all4_MAE','radial_class_MAE','radial_amplitude_error']
    storms=[]
    for sid in sorted({v['storm'] for v in passes}):
        take=[v for v in passes if v['storm']==sid]; row=dict(storm=sid,passes=len(take))
        for k in keys:
            v=np.mean([x[k] for x in take],axis=0); row[k]=v.tolist()
        shapes=[x['centered_radial_shape_error'] for x in take if 'centered_radial_shape_error' in x]
        if shapes: row['centered_radial_shape_error']=float(np.mean(shapes))
        storms.append(row)
    macro={k:np.mean([s[k] for s in storms],axis=0).tolist() for k in keys}
    shapes=[s['centered_radial_shape_error'] for s in storms if 'centered_radial_shape_error' in s]
    if shapes: macro['centered_radial_shape_error']=float(np.mean(shapes))
    result=dict(macro=macro,perstorm=storms,n_storms=len(storms),n_passes=len(passes),n_cells=len(y),
                estimand='Common eligible-cell and observed-ring support; not full-circle truth')
    if perpass: result['perpass']=passes
    return result

def paired_values(candidate, baseline, metric='radial_G'):
    a={r['storm']:r[metric] for r in candidate['perstorm']}; b={r['storm']:r[metric] for r in baseline['perstorm']}
    if set(a)!=set(b): raise ValueError('Different storm membership')
    ids=sorted(a); return ids,np.asarray([a[k] for k in ids]),np.asarray([b[k] for k in ids])

def bootstrap_difference(delta, replicates=100000, seed=2026112505):
    delta=np.asarray(delta,dtype=np.float64)
    if delta.ndim!=1 or len(delta)<2 or not np.isfinite(delta).all(): raise ValueError('Need at least two finite independent storm differences')
    rng=np.random.default_rng(seed); values=np.empty(replicates)
    for start in range(0,replicates,4096):
        count=min(4096,replicates-start); indices=rng.integers(0,len(delta),size=(count,len(delta)))
        values[start:start+count]=delta[indices].mean(1)
    return dict(mean_difference=float(delta.mean()),CI95=np.quantile(values,[.025,.975]).tolist(),replicates=replicates,seed=seed,unit='paired storm',method='percentile bootstrap')

def signflip_p(delta, alternative='lower', replicates=1000000, seed=2026112506):
    delta=np.asarray(delta,dtype=np.float64); n=len(delta)
    if n<2 or not np.isfinite(delta).all(): raise ValueError('Invalid paired differences')
    if alternative not in ['lower','two-sided']: raise ValueError(alternative)
    observed=float(delta.mean()); extreme=0; tol=1e-14
    exact=n<=24; total=(1<<n) if exact else replicates; rng=np.random.default_rng(seed)
    for start in range(0,total,8192):
        count=min(8192,total-start)
        bits=((np.arange(start,start+count,dtype=np.uint32)[:,None]>>np.arange(n,dtype=np.uint32))&1) if exact else rng.integers(0,2,size=(count,n),dtype=np.int8)
        stats=((bits.astype(np.float64)*2-1)*delta).mean(1)
        extreme+=int((stats<=observed+tol).sum()) if alternative=='lower' else int((np.abs(stats)>=abs(observed)-tol).sum())
    return dict(p_value=extreme/total if exact else (extreme+1)/(total+1),alternative=alternative,method='exact paired sign flip' if exact else 'Monte Carlo paired sign flip with +1 correction',draws=total,seed=None if exact else seed,assumption='Paired sign exchangeability under the null')

def holm(p_values):
    p=np.asarray(p_values,dtype=float)
    if np.any((p<0)|(p>1)) or not np.isfinite(p).all(): raise ValueError('Invalid p-values')
    order=np.argsort(p,kind='stable'); adjusted=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]); result=np.empty_like(p)
    result[order]=np.minimum(adjusted,1); return result.tolist()

def comparison(candidate,baseline,replicates=100000):
    ids,a,b=paired_values(candidate,baseline); diff=a-b
    result=bootstrap_difference(diff,replicates)
    _,ma,mb=paired_values(candidate,baseline,'cell_MSE')
    result.update(storms=ids,n_storms=len(ids),candidate_G=float(a.mean()),baseline_G=float(b.mean()),
                  relative_G_reduction=float(1-a.mean()/b.mean()) if b.mean()>0 else None,
                  candidate_MSE=float(ma.mean()),baseline_MSE=float(mb.mean()),MSE_ratio=float(ma.mean()/mb.mean()) if mb.mean()>0 else None,
                  storms_improved=int((diff<0).sum()),storm_differences=diff.tolist(),signflip=signflip_p(diff))
    gate=dict(relative_G=result['relative_G_reduction'] is not None and result['relative_G_reduction']>=.05,
              CI=result['CI95'][1]<0,MSE=ma.mean()<=1.02*mb.mean())
    gate['all']=bool(all(gate.values())); result['practical_gate']={k:bool(v) for k,v in gate.items()}
    result['statistical_superiority']=bool(result['CI95'][1]<0 and result['signflip']['p_value']<.05)
    result['statistical_components']=dict(G_CI_upper_below_zero=bool(result['CI95'][1]<0),one_sided_signflip_p_below_005=bool(result['signflip']['p_value']<.05))
    result['paired_MSE_difference']=bootstrap_difference(ma-mb,replicates)
    result['MSE_guard_interpretation']='The1.02 ratio is a prespecified mean-performance guard, not a completed statistical noninferiority test; MSE difference CI is descriptive.'
    result['not_a_novelty_or_publication_verdict']=True
    result['adoption_gate_interpretation']='New project adoption threshold, not a field-validated minimum important difference; no absolute .005 gate. Sign-flip p is reported separately from adoption.'
    return result

def mechanism_family(evaluations,replicates=100000):
    results=[]
    for a,b in MECHANISM_PAIRS:
        ids,x,y=paired_values(evaluations[a],evaluations[b]); delta=x-y
        boot=bootstrap_difference(delta,replicates);boot['bootstrap_seed']=boot.pop('seed');boot['bootstrap_method']=boot.pop('method')
        perm=signflip_p(delta,'two-sided');perm['signflip_seed']=perm.pop('seed');perm['signflip_method']=perm.pop('method')
        result=dict(candidate=a,comparator=b,**boot,**perm,n_storms=len(ids))
        result['MSE_difference']=evaluations[a]['macro']['cell_MSE']-evaluations[b]['macro']['cell_MSE']; results.append(result)
    for row,p in zip(results,holm([r['p_value'] for r in results])):
        row.update(p_Holm=p,Holm_significant=bool(p<.05),direction='candidate lower' if row['mean_difference']<0 else 'candidate higher' if row['mean_difference']>0 else 'equal')
    return dict(family_size=5,alpha=.05,checkpoint='40_tta',seeds=[2026111201,2026111211,2026111221],unit='storm',results=results,scope='Equal three-seed probability ensembles; conditional on fitted models. CIs descriptive, not simultaneous. Seeds are not additional storms.')

def calibration(d,p,bins=10):
    p=canonical_probability(p); y=d['Yclasses']; w=np.zeros(len(p)); storms=np.unique(d['storm'])
    for sid in storms:
        pids=np.unique(d['pass_id'][d['storm']==sid])
        for pid in pids:
            ix=np.flatnonzero(d['pass_id']==pid); w[ix]=1/(len(storms)*len(pids)*len(ix))
    result=[]
    for k in range(4):
        index=np.minimum((p[:,k]*bins).astype(int),bins-1); rows=[]; ece=0.
        for j in range(bins):
            take=index==j; mass=float(w[take].sum())
            if not mass: continue
            pred=float(np.average(p[take,k],weights=w[take])); obs=float(np.average(y[take,k],weights=w[take])); ece+=mass*abs(pred-obs)
            rows.append(dict(bin=j,weight=mass,predicted_mean=pred,observed_fraction_mean=obs))
        result.append(dict(class_code=CLASSES[k],ECE=ece,bins=rows))
    return dict(weighting='storm/pass/cell equal nesting',classes=result,macro_ECE=float(np.mean([r['ECE'] for r in result])),bin_edges=np.linspace(0,1,bins+1).tolist())

"""Development-selected full fit, feature-only retrospective prediction, then scoring."""
import train_structured_boost as b
import numpy as np,json,time,argparse,joblib

def late_features(mode):
    if mode=='current':
        p=b.BASE/'control/research_v3/CONFIRMATION_INPUTS_v1.npz'
        with np.load(p) as z:d={k:z[k].copy() for k in ['storm','pass_id','tie','xy']};x=z['X'].copy()
    else:
        folder=b.HERE/('short_temporal_inputs_v1' if mode.startswith('short_') else 'temporal_inputs_v1')
        assert (folder/'COMPLETE_test.json').exists()
        with np.load(folder/'trees_test.npz') as z:d={k:z[k].copy() for k in ['storm','pass_id','tie','xy']};x=z['Xtime' if mode.endswith('time') else 'Xmotion'].copy()
    return x,d

def run(mode,lam):
    b.core.GATE.check();out=b.OUT/f'{mode}_R{lam:g}';r=json.loads((out/'RESULT.json').read_text(encoding='utf-8'));steps=r['selected_steps']
    b.core.save(out/'FINAL_SELECTION.json',dict(mode=mode,lambda_radial=lam,steps=steps,selected_from='old40 OOF G then cellMSE',retrospective_exposed=True))
    x,d=b.data(mode);med=np.nan_to_num(np.nanmedian(x,axis=0));rr,cc=np.where(~np.isfinite(x));x[rr,cc]=med[cc];obj=b.Objective(d,lam)
    prior=np.average(d['Yclasses'],axis=0,weights=obj.w);p=np.tile(prior,(len(x),1));bundle=dict(prior=prior,trees=[],medians=med);last=obj.loss(p);history=[];start=time.monotonic()
    for n in range(1,steps+1):
        target=-obj.gradient(p)/obj.w[:,None];target-=target.mean(1)[:,None]
        tree=b.DecisionTreeRegressor(max_depth=5,min_samples_leaf=64,max_features='sqrt',random_state=2026110608+n)
        tree.fit(x,target,sample_weight=obj.w/obj.w.mean());delta=tree.predict(x);lr=.5;accepted=False
        for attempt in range(12):
            proposed=b.project(p+lr*delta);loss=obj.loss(proposed)
            if loss<=last+1e-12:accepted=True;break
            lr*=.5
        if not accepted:lr=0.;proposed=p.copy();loss=last
        p=proposed;last=loss;bundle['trees'].append((lr,tree));history.append(dict(step=n,loss=loss,learning_rate=lr))
    joblib.dump(bundle,out/'FINAL_MODEL.joblib',compress=3);b.core.save(out/'FINAL_TRAINING.json',history)
    xt,dt=late_features(mode);pred=b.predict(bundle,xt,steps)
    np.savez_compressed(out/'RETRO_PREDICTIONS.npz',pred=pred,**dt)
    # Target attachment occurs strictly after predictions have been materialized.
    target=b.tc.rows(True);keep=np.isin(target['tie'],dt['tie']);target={k:v[keep] for k,v in target.items()}
    for k in ['storm','pass_id','tie','xy']:np.testing.assert_array_equal(target[k],dt[k])
    result=dict(status='COMPLETE_RETROSPECTIVE',selected_steps=steps,wall_seconds=time.monotonic()-start,**b.tc.metrics(target,pred))
    b.core.save(out/'RETRO_RESULT.json',result);print(json.dumps(dict(name=out.name,**result['macro'])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='current');ap.add_argument('--radial',type=float,default=0);a=ap.parse_args();run(a.mode,a.radial)

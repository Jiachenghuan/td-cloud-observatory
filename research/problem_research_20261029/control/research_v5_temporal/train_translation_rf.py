import train_structured_boost as b
from sklearn.ensemble import RandomForestRegressor
import numpy as np,json,time,joblib
OUT=b.HERE/'translation_rf_v1';INPUT=b.HERE/'translation_inputs_v1'

def run():
    b.core.GATE.check();assert (INPUT/'COMPLETE.json').exists() or (INPUT/'COMPLETE_dev.json').exists();OUT.mkdir(exist_ok=True)
    with np.load(INPUT/'dev.npz') as z:x=z['X'].copy();ties=z['tie'].copy()
    d=b.tc.rows();take=np.isin(d['tie'],ties);d={k:v[take] for k,v in d.items()};np.testing.assert_array_equal(d['tie'],ties)
    b.core.save(OUT/'PLAN.json',dict(input_representation=str(INPUT),trees=500,leaf=16,max_features='sqrt',threads=4,seed=20261105,sample_weight='storm/pass/cell equal',selection='fixed prefit leaf16 chosen from prior current baseline; no test tuning',test_access=False))
    p=np.full((len(x),4),np.nan);start=time.monotonic()
    for fold in range(5):
        tr=np.flatnonzero(d['fold']!=fold);va=np.flatnonzero(d['fold']==fold);ck=OUT/f'OOF_fold{fold}.npz'
        if ck.exists():
            with np.load(ck) as z:p[va]=z['pred']
            continue
        tx=x[tr].copy();vx=x[va].copy();med=np.nan_to_num(np.nanmedian(tx,axis=0))
        for a in [tx,vx]:rr,cc=np.where(~np.isfinite(a));a[rr,cc]=med[cc]
        dd={k:v[tr] for k,v in d.items()};weights=b.Objective(dd,0).w;weights/=weights.mean()
        model=RandomForestRegressor(n_estimators=500,min_samples_leaf=16,max_features='sqrt',n_jobs=4,random_state=20261105+fold)
        model.fit(tx,dd['Yclasses'],sample_weight=weights);p[va]=model.predict(vx);b.core.GATE.check();np.savez_compressed(ck,pred=p[va]);print('TRANSLATION_RF_FOLD',fold,flush=True)
        del model,tx,vx
    np.savez_compressed(OUT/'OOF.npz',pred=p,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie']);result=b.tc.metrics(d,p)
    b.core.save(OUT/'RESULT.json',dict(status='COMPLETE_OLD40_OOF',wall_seconds=time.monotonic()-start,**result));print(json.dumps(result['macro']),flush=True)

if __name__=='__main__':run()

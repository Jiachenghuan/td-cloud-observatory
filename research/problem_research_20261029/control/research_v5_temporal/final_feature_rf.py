"""Fixed RF full fit for a feature representation selected without retrospective targets."""
import train_structured_boost as b
from sklearn.ensemble import RandomForestRegressor
import numpy as np,json,time,joblib,argparse

def run(source,out):
    b.core.GATE.check();assert (out/'RESULT.json').exists();prior=json.loads((out/'RESULT.json').read_text(encoding='utf-8'))
    b.core.save(out/'FINAL_SELECTION.json',dict(trees=500,leaf=16,max_features='sqrt',seed=20261105,representation=str(source),development_macro=prior['macro'],retrospective_exposed=True))
    with np.load(source/'dev.npz') as z:x=z['X'].copy();ties=z['tie'].copy()
    d=b.tc.rows();take=np.isin(d['tie'],ties);d={k:v[take] for k,v in d.items()};np.testing.assert_array_equal(d['tie'],ties)
    med=np.nan_to_num(np.nanmedian(x,axis=0));rr,cc=np.where(~np.isfinite(x));x[rr,cc]=med[cc];w=b.Objective(d,0).w;w/=w.mean();start=time.monotonic()
    model=RandomForestRegressor(n_estimators=500,min_samples_leaf=16,max_features='sqrt',n_jobs=4,random_state=20261105);model.fit(x,d['Yclasses'],sample_weight=w);b.core.GATE.check();joblib.dump(dict(model=model,imputation_median=med),out/'FINAL_MODEL.joblib',compress=3);del x
    with np.load(source/'test.npz') as z:xx=z['X'].copy();meta={k:z[k].copy() for k in ['storm','pass_id','tie','xy']}
    rr,cc=np.where(~np.isfinite(xx));xx[rr,cc]=med[cc];pred=model.predict(xx);np.savez_compressed(out/'RETRO_PREDICTIONS.npz',pred=pred,**meta)
    d=b.tc.rows(True);take=np.isin(d['tie'],meta['tie']);d={k:v[take] for k,v in d.items()}
    for k,v in meta.items():np.testing.assert_array_equal(d[k],v)
    result=dict(status='COMPLETE_RETROSPECTIVE',wall_seconds=time.monotonic()-start,predictions_saved_before_target_attachment=True,**b.tc.metrics(d,pred));b.core.save(out/'RETRO_RESULT.json',result);print(json.dumps(dict(name=str(out.name),**result['macro'])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--short',action='store_true');ap.add_argument('--wv',action='store_true');ap.add_argument('--mode',choices=['repeat_current','eulerian','motion','translation','full_translation'],required=True);a=ap.parse_args();assert not(a.short and a.wv)
    if a.mode=='full_translation':source=b.HERE/'translation_inputs_v1';out=b.HERE/'translation_rf_v1'
    else:source=b.HERE/('compact_wv_inputs_v1' if a.wv else 'compact_short_inputs_v1' if a.short else 'compact_inputs_v1')/a.mode;out=b.HERE/('compact_wv_rf_v1' if a.wv else 'compact_short_rf_v1' if a.short else 'compact_rf_v1')/a.mode
    run(source,out)

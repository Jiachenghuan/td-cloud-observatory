"""All predeclared input-defined evolution strata; secondary development diagnostics."""
import train_composition as t
import numpy as np,json
B=t.BASE;H=t.HERE

def stats(d,p,g):
    out={}
    for group in np.unique(g):
        take=g==group;storms=[]
        for st in np.unique(d['storm'][take]):
            pp=[]
            for pid in np.unique(d['pass_id'][take&(d['storm']==st)]):
                ix=take&(d['pass_id']==pid);err=p[ix]-d['Yclasses'][ix]
                pp.append(np.r_[np.mean(err**2),np.mean(abs(err),axis=0)])
            storms.append(dict(storm=str(st),values=np.mean(pp,axis=0).tolist()))
        out[str(group)]=dict(n_cells=int(take.sum()),n_storms=len(storms),n_passes=len(np.unique(d['pass_id'][take])),macro=np.mean([v['values'] for v in storms],axis=0).tolist(),perstorm=storms)
    return out

def run():
    with np.load(H/'DYNAMIC_STRATA_DEV.npz') as z:g=z['group'].copy();ties=z['tie'].copy()
    d=t.rows();take=np.isin(d['tie'],ties);d={k:v[take] for k,v in d.items()};np.testing.assert_array_equal(d['tie'],ties)
    models={};root=B/'design/research_v5_temporal'
    with np.load(root/'temporal_current_v2/OOF_PREDICTIONS.npz') as z:np.testing.assert_array_equal(z['tie'],ties);models['current_RF']=z['RF500_leaf16'].copy()
    for mode in ['time','motion']:
        for lam in [0,5]:
            path=H/'neural_v1'/f'{mode}_w16_R{lam}'
            if (path/'RESULT.json').exists():
                r=json.loads((path/'RESULT.json').read_text());z=np.load(path/'OOF.npz');np.testing.assert_array_equal(z['tie'],ties);models[f'{mode}_UNet_R{lam}']=z[str(r['selected_epoch'])].copy();z.close()
        folder=root/f'temporal_{mode}_v2'
        for leaf in [4,16]:
            files=[folder/'oof_folds'/f'RF500_leaf{leaf}_fold{fold}.npz' for fold in range(5)]
            if all(p.exists() for p in files):
                pred=np.full((len(ties),4),np.nan)
                for p in files:
                    with np.load(p) as z:pred[z['validation_indices']]=z['prediction']
                assert np.isfinite(pred).all();models[f'{mode}_RF_leaf{leaf}']=pred
    result={name:stats(d,p,g) for name,p in models.items()};contrasts=[];rng=np.random.default_rng(2026110517)
    for name,model in result.items():
        if name=='current_RF':continue
        for group,score in model.items():
            ref=result['current_RF'][group];a=np.array([s['values'][0] for s in score['perstorm']]);bb=np.array([s['values'][0] for s in ref['perstorm']]);delta=a-bb
            boot=delta[rng.integers(len(delta),size=(20000,len(delta)))].mean(1)
            contrasts.append(dict(model=name,group=group,delta_MSE=float(delta.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),relative_MSE_change=float(delta.mean()/bb.mean())))
    t.core.save(H/'DYNAMIC_DEVELOPMENT_DIAGNOSTIC.json',dict(status='EXPLORATORY_OLD40_SECONDARY_NOT_SUCCESS_OVERRIDE',columns=['cell_MSE','class0_MAE','class1_MAE','class2_MAE','class4_MAE'],models=result,vs_static_RF=contrasts))
    print(json.dumps([v for v in contrasts if v['group'] in ['cold_cooling','cold_stable']],indent=2))

if __name__=='__main__':run()

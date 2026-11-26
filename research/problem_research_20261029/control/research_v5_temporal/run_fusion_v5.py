"""Three predeclared convex weights; developmental selection only."""
import json, hashlib, numpy as np
import train_composition as t
HERE=t.HERE;OUT=HERE/'fusion_v1';PACKAGE=t.ROOT/'output/research_temporal_v5'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def run():
    t.core.GATE.check();plan=read(OUT/'PLAN.json');assert plan['weights_neural']==[.25,.5,.75]
    for mode in ['current','time','motion']:
        assert (t.BASE/'design/research_v5_temporal'/f'wv_{mode}_v1/RESULT.json').exists(),mode
    assert (HERE/'neural_v1/wv_motion_w16_R0/RETRO_RESULT.json').exists()
    allmodels=read(PACKAGE/'ALL_MODELS.json')
    pool=[k.removesuffix('::dev') for k in allmodels if k.startswith('TREE/wv_') and k.endswith('::dev')]
    order=lambda k:(allmodels[k+'::dev']['macro']['radial_G'],allmodels[k+'::dev']['macro']['cell_MSE'],k)
    reference=min(pool,key=order);_,folder,key=reference.split('/')
    tree=t.BASE/'design/research_v5_temporal'/folder;nn=HERE/'neural_v1/wv_motion_w16_R0';epoch=read(nn/'RESULT.json')['selected_epoch'];assert epoch==120
    with np.load(tree/'OOF_PREDICTIONS.npz') as z:base=z[key].copy();meta={k:z[k].copy() for k in ['storm','pass_id','tie','xy','fold']}
    with np.load(nn/'OOF.npz') as z:
        for k in ['storm','pass_id','tie']:np.testing.assert_array_equal(z[k],meta[k])
        net=z[str(epoch)].copy()
    full=t.rows();take=np.isin(full['tie'],meta['tie']);d={k:v[take] for k,v in full.items()}
    for k in meta:np.testing.assert_array_equal(d[k],meta[k])
    audit=read(HERE/'WV_NN_FOLD_BINDING_AUDIT.json');assert audit['status']=='PASS'
    identity='\n'.join(f'{tie}\t{storm}\t{int(fold)}' for tie,storm,fold in zip(d['tie'],d['storm'],d['fold']))
    foldhash=hashlib.sha256(identity.encode('utf8')).hexdigest()
    assert audit['models']['motion']['eligible_cohort_and_fixed_fold_sha256']==foldhash
    assert audit['models']['motion']['selected_epoch']==epoch
    evaluations={str(w):t.metrics(d,(1-w)*base+w*net) for w in [0,.25,.5,.75,1]}
    baseMSE=evaluations['0']['macro']['cell_MSE'];candidates=[0]+[w for w in [.25,.5,.75] if evaluations[str(w)]['macro']['cell_MSE']<=1.02*baseMSE and evaluations[str(w)]['macro']['radial_G']<evaluations['0']['macro']['radial_G']]
    best=min(candidates,key=lambda w:(evaluations[str(w)]['macro']['radial_G'],evaluations[str(w)]['macro']['cell_MSE'],w))
    t.core.save(OUT/'DEVELOPMENT_SELECTION.json',dict(reference=reference,neural_epoch=epoch,selected_neural_weight=best,eligible_weights=candidates,evaluations=evaluations,retrospective_used_for_selection=False,adaptive_exploration=True,training_fold_binding_audit=str(HERE/'WV_NN_FOLD_BINDING_AUDIT.json'),eligible_cohort_and_fixed_fold_sha256=foldhash))
    np.savez_compressed(OUT/'OOF.npz',pred=(1-best)*base+best*net,**meta)
    t.core.save(OUT/'RESULT.json',dict(status='COMPLETE_OLD40_OOF',macro=evaluations[str(best)]['macro'],weight=best,reference=reference,new_fitted_models=0,**{k:v for k,v in evaluations[str(best)].items() if k!='macro'}))
    # Only now apply the fixed weight to already-generated retrospective forecasts.
    with np.load(tree/'FEATURE_ONLY_RETROSPECTIVE_PREDICTIONS.npz') as z:base=z[key].copy();meta={k:z[k].copy() for k in ['storm','pass_id','tie','xy']}
    with np.load(nn/'RETRO_PREDICTIONS.npz') as z:
        for k in ['storm','pass_id','tie']:np.testing.assert_array_equal(z[k],meta[k])
        net=z['pred'].copy()
    pred=(1-best)*base+best*net;np.savez_compressed(OUT/'RETRO_PREDICTIONS.npz',pred=pred,**meta)
    full=t.rows(True);take=np.isin(full['tie'],meta['tie']);d={k:v[take] for k,v in full.items()}
    for k in meta:np.testing.assert_array_equal(d[k],meta[k])
    ev=t.metrics(d,pred);t.core.save(OUT/'RETRO_RESULT.json',dict(status='COMPLETE_RETROSPECTIVE',weight=best,reference=reference,predictions_saved_before_target_attachment=True,**ev))
    print(json.dumps(dict(reference=reference,selected_weight=best,development=evaluations[str(best)]['macro'],retrospective=ev['macro'])),flush=True)
    # Matched two-family tree combination, frozen before any blend calculation.
    amendment=read(OUT/'TREE_CONTROL_AMENDMENT.json');assert amendment['HGB_weights']==[0,.25,.5,.75,1]
    rf=min([k for k in pool if k.endswith('/RF500_leaf16')],key=order)
    hgb=min([k for k in pool if k.endswith('/HGB4_normalized')],key=order)
    control=OUT/'tree_control';control.mkdir(exist_ok=True)
    def load(name,test=False):
        _,folder,key=name.split('/')
        path=t.BASE/'design/research_v5_temporal'/folder/('FEATURE_ONLY_RETROSPECTIVE_PREDICTIONS.npz' if test else 'OOF_PREDICTIONS.npz')
        with np.load(path) as z:return z[key].copy(),{k:z[k].copy() for k in ['storm','pass_id','tie','xy']+([] if test else ['fold'])}
    rp,meta=load(rf);hp,hm=load(hgb)
    for k in meta:np.testing.assert_array_equal(meta[k],hm[k])
    full=t.rows();take=np.isin(full['tie'],meta['tie']);d={k:v[take] for k,v in full.items()}
    for k in meta:np.testing.assert_array_equal(d[k],meta[k])
    evs={str(w):t.metrics(d,(1-w)*rp+w*hp) for w in [0,.25,.5,.75,1]}
    eligible=[w for w in [0,.25,.5,.75,1] if evs[str(w)]['macro']['cell_MSE']<=1.02*baseMSE]
    weight=min(eligible,key=lambda w:(evs[str(w)]['macro']['radial_G'],evs[str(w)]['macro']['cell_MSE'],w))
    t.core.save(OUT/'TREE_CONTROL_SELECTION.json',dict(RF=rf,HGB=hgb,selected_HGB_weight=weight,evaluations=evs,eligible_weights=eligible,retrospective_used_for_selection=False))
    np.savez_compressed(control/'OOF.npz',pred=(1-weight)*rp+weight*hp,**meta)
    t.core.save(control/'RESULT.json',dict(status='COMPLETE_OLD40_OOF',macro=evs[str(weight)]['macro'],weight=weight,reference=[rf,hgb],new_fitted_models=0))
    rp,meta=load(rf,True);hp,hm=load(hgb,True)
    for k in meta:np.testing.assert_array_equal(meta[k],hm[k])
    pred=(1-weight)*rp+weight*hp;np.savez_compressed(control/'RETRO_PREDICTIONS.npz',pred=pred,**meta)
    full=t.rows(True);take=np.isin(full['tie'],meta['tie']);d={k:v[take] for k,v in full.items()}
    for k in meta:np.testing.assert_array_equal(d[k],meta[k])
    ev=t.metrics(d,pred);t.core.save(control/'RETRO_RESULT.json',dict(status='COMPLETE_RETROSPECTIVE',weight=weight,**ev))
    print(json.dumps(dict(control='TREE_pair',RF=rf,HGB=hgb,selected_weight=weight,development=evs[str(weight)]['macro'],retrospective=ev['macro'])),flush=True)
if __name__=='__main__':run()

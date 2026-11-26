"""Re-evaluate saved predictions on exact identities; paired storm uncertainty."""
from pathlib import Path
import json, hashlib
import numpy as np
import train_composition as t
HERE=Path(__file__).resolve().parent
DES=t.BASE/'design/research_v5_temporal'
OUT=t.ROOT/'output/research_temporal_v5'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def main():
    t.core.GATE.check();OUT.mkdir(parents=True,exist_ok=True)
    targets={'dev':t.rows(),'retro':t.rows(True)};models={}; predictions={}
    indices={s:{str(k):i for i,k in enumerate(d['tie'])} for s,d in targets.items()}
    def add(name,split,pred,ties,source,training,extra=None):
        ids=np.array([indices[split][str(k)] for k in ties]);d={k:v[ids] for k,v in targets[split].items()}
        assert len(set(ties))==len(ties);np.testing.assert_array_equal(d['tie'],ties)
        assert np.min(pred)>=-1e-7 and np.max(pred)<=1+1e-7
        if split=='dev':
            identity='\n'.join(f'{tie}\t{storm}\t{int(fold)}' for tie,storm,fold in zip(d['tie'],d['storm'],d['fold']))
            training['eligible_cohort_and_fixed_fold_sha256']=hashlib.sha256(identity.encode('utf8')).hexdigest()
            training['identity_basis']='Saved OOF row identities with canonical fixed storm folds; per-fit implementation checked separately, not inferred from counts.'
        ev=t.metrics(d,pred);key=name+'::'+split
        models[key]=dict(name=name,split=split,source=str(source.relative_to(t.ROOT)),prediction_sha256=hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest(),training=training,nstorms=len(set(d['storm'])),npasses=len(set(d['pass_id'])),nrows=len(ids),**ev,**(extra or {}))
        predictions[key]=(pred,d)
    for folder in sorted((HERE/'neural_v1').iterdir()):
        if not (folder/'RESULT.json').exists():continue
        result=read(folder/'RESULT.json');epoch=str(result['selected_epoch'])
        with np.load(folder/'OOF.npz') as z:ties=z['tie'].copy();p=z[epoch].copy()
        extra=dict(parameters=result['parameters'],epoch=int(epoch));training=dict(nrows=len(ties),npasses=len(set(targets['dev']['pass_id'][[indices['dev'][str(k)] for k in ties]])))
        add('NN/'+folder.name,'dev',p,ties,folder/'OOF.npz',training,extra)
        if (folder/'RETRO_RESULT.json').exists():
            with np.load(folder/'RETRO_PREDICTIONS.npz') as z:add('NN/'+folder.name,'retro',z['pred'],z['tie'],folder/'RETRO_PREDICTIONS.npz',training,extra)
    for family in ['compact_rf_v1','compact_short_rf_v1','compact_wv_rf_v1']:
        if not (HERE/family).exists():continue
        for folder in sorted((HERE/family).iterdir()):
            if not (folder/'RESULT.json').exists():continue
            with np.load(folder/'OOF.npz') as z:
                training=dict(nrows=len(z['tie']),npasses=len(set(z['pass_id'])))
                add(family+'/'+folder.name,'dev',z['pred'],z['tie'],folder/'OOF.npz',training)
            if (folder/'RETRO_RESULT.json').exists():
                with np.load(folder/'RETRO_PREDICTIONS.npz') as z:add(family+'/'+folder.name,'retro',z['pred'],z['tie'],folder/'RETRO_PREDICTIONS.npz',training)
    designfolders=['temporal_current_v2','temporal_time_v2','temporal_motion_v2','short_current_v1','short_long_time_v1','short_time_v1','short_motion_v1','wv_current_v1','wv_time_v1','wv_motion_v1']
    for fn in designfolders:
        folder=DES/fn
        if not (folder/'OOF_EVALUATION.json').exists():continue
        with np.load(folder/'OOF_PREDICTIONS.npz') as z:
            training=dict(nrows=len(z['tie']),npasses=len(set(z['pass_id'])))
            for key in z.files:
                if z[key].shape==(len(z['tie']),4):add('TREE/'+fn+'/'+key,'dev',z[key],z['tie'],folder/'OOF_PREDICTIONS.npz',training)
        if (folder/'RETROSPECTIVE_EVALUATION.json').exists():
            with np.load(folder/'FEATURE_ONLY_RETROSPECTIVE_PREDICTIONS.npz') as z:
                for key in z.files:
                    if z[key].shape==(len(z['tie']),4):add('TREE/'+fn+'/'+key,'retro',z[key],z['tie'],folder/'FEATURE_ONLY_RETROSPECTIVE_PREDICTIONS.npz',training)
    folder=HERE/'fusion_v1'
    if (folder/'RESULT.json').exists():
        result=read(folder/'RESULT.json')
        with np.load(folder/'OOF.npz') as z:
            training=dict(nrows=len(z['tie']),npasses=len(set(z['pass_id'])))
            add('fusion_v1/WV_motion_plus_tree','dev',z['pred'],z['tie'],folder/'OOF.npz',training,dict(weight=result['weight'],reference=result['reference']))
        if (folder/'RETRO_RESULT.json').exists():
            with np.load(folder/'RETRO_PREDICTIONS.npz') as z:add('fusion_v1/WV_motion_plus_tree','retro',z['pred'],z['tie'],folder/'RETRO_PREDICTIONS.npz',training,dict(weight=result['weight'],reference=result['reference']))
    folder=HERE/'fusion_v1/tree_control'
    if (folder/'RESULT.json').exists():
        result=read(folder/'RESULT.json')
        with np.load(folder/'OOF.npz') as z:
            training=dict(nrows=len(z['tie']),npasses=len(set(z['pass_id'])))
            add('fusion_v1/TREE_pair_control','dev',z['pred'],z['tie'],folder/'OOF.npz',training,dict(weight=result['weight'],reference=result['reference']))
        if (folder/'RETRO_RESULT.json').exists():
            with np.load(folder/'RETRO_PREDICTIONS.npz') as z:add('fusion_v1/TREE_pair_control','retro',z['pred'],z['tie'],folder/'RETRO_PREDICTIONS.npz',training,dict(weight=result['weight'],reference=result['reference']))
    pairs=[]
    def compare(a,b,label):
        for split in ['dev','retro']:
            ak,bk=a+'::'+split,b+'::'+split
            if ak not in models or bk not in models:continue
            pa,da=predictions[ak];pb,db=predictions[bk]
            if np.array_equal(da['tie'],db['tie']):
                # Identical targets/support: reuse already independently evaluated predictions.
                common=da['tie'];d=da;ea=models[ak];eb=models[bk]
            else:
                common=np.intersect1d(da['tie'],db['tie']);ia=np.flatnonzero(np.isin(da['tie'],common));ib=np.flatnonzero(np.isin(db['tie'],common));np.testing.assert_array_equal(da['tie'][ia],db['tie'][ib])
                d={k:v[ia] for k,v in da.items()};ea=t.metrics(d,pa[ia]);eb=t.metrics(d,pb[ib])
            sa={x['storm']:x for x in ea['perstorm']};sb={x['storm']:x for x in eb['perstorm']};storms=sorted(sa);assert storms==sorted(sb)
            rng=np.random.default_rng(2026110507);boot=rng.integers(len(storms),size=(20000,len(storms)));stats={}
            for metric in ['radial_G','cell_MSE','cell_MAE','radial_all4_MAE']:
                delta=np.array([sa[s][metric]-sb[s][metric] for s in storms]);ci=np.quantile(delta[boot].mean(1),[.025,.975]);aa=ea['macro'][metric];bb=eb['macro'][metric]
                stats[metric]=dict(candidate=aa,baseline=bb,delta=float(delta.mean()),CI95=ci.tolist(),relative_reduction=1-aa/bb,improved_storms=int((delta<0).sum()))
            g,m=stats['radial_G'],stats['cell_MSE'];gate=dict(relative_10pct=g['relative_reduction']>=.10,absolute_005=g['delta']<=-.005,MSE_no_more_2pct=m['candidate']<=1.02*m['baseline'],CI_upper_negative=g['CI95'][1]<0)
            pairs.append(dict(label=label,candidate=a,baseline=b,split=split,nstorms=len(storms),npasses=len(set(d['pass_id'])),nrows=len(common),matched_training_cohort_and_fixed_folds=models[ak]['training']==models[bk]['training'],statistics=stats,gate=gate,passes_all=all(gate.values()) and models[ak]['training']==models[bk]['training']))
    for prefix in ['short','wv']:
        for family in ['RF500_leaf16','HGB4_normalized']:
            compare(f'TREE/{prefix}_motion_v1/{family}',f'TREE/{prefix}_time_v1/{family}',prefix+' dense motion vs raw stack')
            compare(f'TREE/{prefix}_time_v1/{family}',f'TREE/{prefix}_current_v1/{family}',prefix+' history vs current')
        compare(f'NN/{prefix}_motion_w16_R0',f'NN/{prefix}_time_w16_R0',prefix+' NN motion vs raw stack')
        compare(f'NN/{prefix}_time_w16_R0',f'NN/{prefix}_current_w16_R0',prefix+' NN history vs current')
    for mode in ['current','time','motion']:
        compare(f'NN/wv_{mode}_w16_R0',f'NN/short_{mode}_w16_R0','B10 added: NN '+mode)
        for family in ['RF500_leaf16','HGB4_normalized']:compare(f'TREE/wv_{mode}_v1/{family}',f'TREE/short_{mode}_v1/{family}','B10 added: '+mode+' '+family)
    for family in ['RF500_leaf16','HGB4_normalized']:compare('TREE/temporal_motion_v2/'+family,'TREE/temporal_time_v2/'+family,'long dense motion vs raw stack '+family)
    compare('NN/motion_w16_R0','NN/time_w16_R0','long NN motion vs raw stack')
    for mode in ['eulerian','motion']:compare('compact_wv_rf_v1/'+mode,'compact_short_rf_v1/'+mode,'B10 added: compact '+mode+' RF')
    compare('TREE/short_time_v1/RF500_leaf16','TREE/short_long_time_v1/RF500_leaf16','10min vs 30min, matched cohort and RF')
    for family in ['compact_rf_v1','compact_short_rf_v1','compact_wv_rf_v1']:
        for mode in ['eulerian','repeat_current','translation']:compare(family+'/motion',family+'/'+mode,family+' motion vs '+mode)
    for mode in ['current','time','motion']:compare(f'NN/{mode}_w16_R5',f'NN/{mode}_w16_R0','radial objective '+mode)
    references={}
    for group,prefix in [('long','temporal'),('short','short'),('wv','wv')]:
        pool=[k.removesuffix('::dev') for k in models if k.endswith('::dev') and any(k.startswith('TREE/'+prefix+'_'+mode+'_v'+('2' if group=='long' else '1')+'/') for mode in ['current','time','motion'])]
        controls={'long':'compact_rf_v1','short':'compact_short_rf_v1','wv':'compact_wv_rf_v1'}[group]
        for mode in ['repeat_current','eulerian','translation']:
            name=controls+'/'+mode
            if name+'::dev' in models:pool.append(name)
        if group=='wv' and 'fusion_v1/TREE_pair_control::dev' in models:pool.append('fusion_v1/TREE_pair_control')
        if not pool:continue
        ref=min(pool,key=lambda k:(models[k+'::dev']['macro']['radial_G'],models[k+'::dev']['macro']['cell_MSE'],k));references[group]=dict(selected=ref,eligible=pool,criterion='Minimum development G, then MSE; retrospective never used')
        fam={'long':'compact_rf_v1','short':'compact_short_rf_v1','wv':'compact_wv_rf_v1'}[group]
        nmode={'long':'motion','short':'short_motion','wv':'wv_motion'}[group]
        for candidate in [fam+'/motion','NN/'+nmode+'_w16_R0']+(['fusion_v1/WV_motion_plus_tree'] if group=='wv' else []):compare(candidate,ref,group+' vs strongest development-selected tree baseline')
    save(OUT/'ALL_MODELS.json',models);save(OUT/'PAIRED_COMPARISONS.json',pairs);save(OUT/'REFERENCE_SELECTION.json',references)
    rows=[dict(model=m['name'],split=m['split'],storms=m['nstorms'],passes=m['npasses'],cells=m['nrows'],G=m['macro']['radial_G'],MSE=m['macro']['cell_MSE'],MAE=m['macro']['cell_MAE']) for m in models.values()]
    save(OUT/'SUMMARY_TABLE.json',rows)
    print(json.dumps(dict(model_evaluations=len(models),paired_comparisons=len(pairs),complete_gates_passed=[{'label':p['label'],'split':p['split']} for p in pairs if p['passes_all']],references=references),ensure_ascii=False))
if __name__=='__main__':main()

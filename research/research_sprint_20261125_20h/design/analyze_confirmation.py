"""Hash-bound blind-prediction lock and one controller-authorized confirmation."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json
import numpy as np
from evaluation_core import (read, sha, canonical_probability, validate_reference, evaluate,
                             comparison, mechanism_family, bootstrap_difference, paired_values, calibration)
from reference_operators import fine_to_queries, evaluate_queries
from select_development import HERE, SEEDS, CONFIGS, contract_hashes, required_predictions, save_once

CODE_FILES = ['evaluation_core.py','reference_operators.py','select_development.py','analyze_confirmation.py']

def implementation_lock():
    path = HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json'
    lock = read(path)
    if lock['status'] != 'TESTED_AND_FROZEN_BEFORE_CONFIRMATION_ACCESS' or set(lock['code_hashes']) != set(CODE_FILES):
        raise ValueError('Analysis implementation is not frozen')
    for name,digest in lock['code_hashes'].items():
        if sha(HERE/name) != digest:
            raise ValueError('Frozen analysis changed: '+name)
    if lock['contract_hashes'] != contract_hashes():
        raise ValueError('Analysis contract changed')
    return sha(path)

def freeze_predictions(execution, output):
    """Does not open any fresh reference or support mask."""
    execution, output = Path(execution), Path(output)
    impl_sha = implementation_lock()
    selection_path=HERE/'DEVELOPMENT_SELECTION.json'; selection=read(selection_path)
    if selection['status'] != 'FROZEN_ONCE_EXPOSED20_DEVELOPMENT_SELECTION' or selection['contract_hashes'] != contract_hashes():
        raise ValueError('Development selection not frozen')
    if selection['new_confirmation_labels_read'] is not False or selection['seeds'] != SEEDS:
        raise ValueError('Invalid selection exposure/seed record')
    if selection['selection_code_sha256']!=sha(HERE/'select_development.py') or selection['evaluation_code_sha256']!=sha(HERE/'evaluation_core.py'):
        raise ValueError('Selection implementation changed')
    if selection['required_confirmation_predictions'] != required_predictions(selection):
        raise ValueError('Changed required inference policies')
    input_path=execution/'confirmation_inputs/READY.json'; inputs=read(input_path); input_sha=sha(input_path)
    if inputs['status'] != 'COMPLETE_IR_ONLY_NO_NEW_REFERENCE_READ' or inputs['target_labels_or_masks_read'] is not False:
        raise ValueError('Final blind inputs are not frozen')
    source_path=execution/'source/FINAL_MANIFEST.json'; plan_path=execution/'source/PLAN.json'
    if sha(source_path) != inputs['source_manifest_sha256']:
        raise ValueError('Input membership/source manifest mismatch')
    plan=read(plan_path)
    if plan['target_ready_storms'] != 40 or plan['maximum_full_DPR_admissions'] != 44:
        raise ValueError('Changed stopping plan')
    records=inputs['records']; pids=[r['pass_id'] for r in records]; storms=[r['storm'] for r in records]
    if len(pids)!=len(set(pids)) or len(set(storms))>40:
        raise ValueError('Invalid confirmation membership')
    allowed={r['ATCF_ID'] for r in plan['candidates']}
    if not set(storms).issubset(allowed) or set(storms)&set(plan['excluded_storms']):
        raise ValueError('Confirmation membership violates frozen exposure exclusions')
    for r in records:
        if sha(execution/'confirmation_inputs'/Path(r['file']).name) != r['sha256']:
            raise ValueError('Blind input changed')
    entries=[]
    for requested in required_predictions(selection):
        m,s,e=requested['config'],requested['seed'],requested['epoch']
        path=execution/'confirmation_predictions'/m/f'seed{s}'/f'PRED_epoch{e}.npz'
        report=read(path.with_suffix('.json'))
        if report['status']!='COMPLETE_BLIND_IR_ONLY_PREDICTION' or report['new_reference_or_support_read'] is not False:
            raise ValueError('Prediction was not blind')
        if (report['config'],report['seed'],report['epoch'])!=(m,s,e) or report['input_ready_sha256']!=input_sha:
            raise ValueError('Prediction identity/input mismatch')
        if report['prediction_sha256']!=sha(path) or report['D4_transforms']!=8:
            raise ValueError('Prediction hash or policy mismatch')
        model=execution/'checkpoints'/f'B0_seed{s}_epoch160.pt' if m=='B0' else execution/'models'/m/f'seed{s}'/f'MODEL_epoch{e}.pt'
        if sha(model)!=report['checkpoint_sha256']:
            raise ValueError('Prediction checkpoint changed')
        # Verify saved identities and shapes without consulting reference-derived rows.
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['pass_id'],pids);np.testing.assert_array_equal(z['storm'],storms)
            np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
            if z['fine_prob'].shape!=(len(pids),4,260,260) or z['full_prob'].shape!=(len(pids),4,65,65):
                raise ValueError('Invalid blind output shape')
        entries.append(dict(**requested,file=str(path.resolve()),prediction_sha256=sha(path),sidecar_sha256=sha(path.with_suffix('.json')),
                            checkpoint_sha256=report['checkpoint_sha256'],input_ready_sha256=input_sha,predictor_sha256=report['predictor_sha256'],new_reference_or_support_read=False))
    diagnostic_path=execution/'teacher_confirmation_diagnostic/PREDICTIONS.npz'
    diagnostic=dict(status='NOT_AVAILABLE_AT_PREDICTION_FREEZE',protocol_sha256=sha(HERE/'PMW_DIAGNOSTIC_SUPPLEMENT.json'))
    if diagnostic_path.exists():
        ready_path=diagnostic_path.parent/'READY.json';plan_diag_path=diagnostic_path.parent/'PLAN.json'
        report=read(ready_path);plan_diag=read(plan_diag_path)
        if report['status']!='COMPLETE_FROZEN_INPUT_ONLY_PMW_DIAGNOSTIC' or report['fresh_reference_categories_or_masks_read'] is not False:
            raise ValueError('PMW diagnostic was not blind')
        if report['prediction_sha256']!=sha(diagnostic_path) or report['plan_sha256']!=sha(plan_diag_path) or plan_diag['selection_sha256']!=sha(selection_path) or plan_diag['source_manifest_sha256']!=sha(source_path):
            raise ValueError('PMW diagnostic binding mismatch')
        if plan_diag['teacher_lock_sha256']!=sha(execution/'teacher/PSEUDO_LOCK.json') or plan_diag['supplement_sha256']!=diagnostic['protocol_sha256']:
            raise ValueError('PMW diagnostic teacher changed')
        if plan_diag['equivalence_sha256']!=sha(execution/'PMW_DIAGNOSTIC_INPUT_EQUIVALENCE.json') or plan_diag['predictor_sha256']!=sha(execution/'predict_pmw_diagnostic.py'):
            raise ValueError('PMW feature equivalence audit/predictor mismatch')
        if len(plan_diag['model_checkpoints'])!=5:raise ValueError('Need all five frozen PMW teachers')
        for model in plan_diag['model_checkpoints']:
            if sha(execution/'teacher'/f'TEACHER_fold{model["fold"]}.pt')!=model['sha256']:raise ValueError('PMW model mismatch')
        if any(r['radar_or_type_fields_read'] is not False for r in report['records']):raise ValueError('PMW predictor read reference fields')
        with np.load(diagnostic_path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['pass_id'],pids);np.testing.assert_array_equal(z['storm'],storms);np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
            if z['probability'].shape!=(len(pids),4,65,65) or z['feature_valid'].shape!=(len(pids),65,65):raise ValueError('PMW diagnostic shape mismatch')
        diagnostic.update(status='FROZEN_BLIND_PMW_DIAGNOSTIC',file=str(diagnostic_path.resolve()),prediction_sha256=sha(diagnostic_path),ready_sha256=sha(ready_path),plan_sha256=sha(plan_diag_path))
    result=dict(status='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS',UTC=datetime.now(timezone.utc).isoformat(),
                contract_hashes=contract_hashes(),analysis_implementation_lock_sha256=impl_sha,selection_sha256=sha(selection_path),
                input_ready_sha256=input_sha,source_manifest_sha256=sha(source_path),source_plan_sha256=sha(plan_path),
                predictions=entries,pass_ids=pids,storms=sorted(set(storms)),new_confirmation_labels_read=False,PMW_diagnostic=diagnostic)
    if output.exists():
        old=read(output)
        if {k:v for k,v in old.items() if k!='UTC'}!={k:v for k,v in result.items() if k!='UTC'}:
            raise ValueError('Cannot replace frozen predictions')
        return old
    save_once(output,result);return result

def load_reference(path):
    with np.load(path,allow_pickle=False) as z:
        d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','tie','xy','query_classes','native_id']}
    validate_reference(d)
    if not np.isfinite(d['xy']).all() or not np.all(d['xy']/16==np.round(d['xy']/16)):
        raise ValueError('Invalid fixed16km grid coordinates')
    if d['query_classes'].shape!=(len(d['tie']),64) or d['native_id'].shape!=d['query_classes'].shape:
        raise ValueError('Changed reference operator')
    count=((d['query_classes']>=0)&(d['query_classes']<4)).sum(1)
    if (count<52).any():raise ValueError('Changed52/64 eligibility')
    reconstructed=np.stack([(d['query_classes']==k).sum(1)/count for k in range(4)],1)
    np.testing.assert_allclose(reconstructed,d['Yclasses'],rtol=0,atol=1e-6)
    return d

def native_summary(rows):
    keys=['pooled_native_NLL_clip1e7','point_native_NLL_clip1e7','clipped_NLL_difference','unclipped_Jensen_gap','native_Brier','mean_effective_query_fraction','target_probability_below_1e7_fraction']
    macro={};available={}
    for key in keys:
        values=[];passes=0
        for sid in sorted({r['storm'] for r in rows}):
            take=[r[key] for r in rows if r['storm']==sid and r[key] is not None];passes+=len(take)
            if take:values.append(float(np.mean(take)))
        macro[key]=float(np.mean(values)) if values else None;available[key]=dict(storms=len(values),passes=passes)
    return dict(macro=macro,available=available,perpass=rows,scope='Descriptive native-footprint diagnostic on available observed support, not2km truth; Jensen statement applies only to unclipped positive probabilities.')

def extract_entry(entry,d):
    path=Path(entry['file'])
    if sha(path)!=entry['prediction_sha256']:raise ValueError('Prediction hash mismatch')
    with np.load(path,allow_pickle=False) as z:
        fine=z['fine_prob'];coarse=z['full_prob'];pids=z['pass_id'].astype(str);storms=z['storm'].astype(str)
        np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
    if fine.shape!=(len(pids),4,260,260) or coarse.shape!=(len(pids),4,65,65):raise ValueError('Invalid prediction shape')
    if len(set(pids))!=len(pids) or set(pids)!=set(d['pass_id']):raise ValueError('Pass membership mismatch')
    full=np.full(d['Yclasses'].shape,np.nan);observed=full.copy();native=[];rounding=[];maxdiff=0.
    for i,pid in enumerate(pids):
        ix=np.flatnonzero(d['pass_id']==pid)
        if not (d['storm'][ix]==storms[i]).all():raise ValueError('Storm identity mismatch')
        normalized,receipt=canonical_probability(np.moveaxis(fine[i],0,-1),with_receipt=True)
        rounding.append(dict(pass_id=pid,**receipt))
        error=float(np.max(np.abs(fine[i].reshape(4,65,4,65,4).mean((2,4),dtype=np.float64)-coarse[i])))
        if error>2e-6:raise ValueError('Saved fullcell output not4x4 probability mean')
        maxdiff=max(maxdiff,error)
        query=fine_to_queries(np.moveaxis(normalized,-1,0),d['xy'][ix])
        full[ix],observed[ix],diag=evaluate_queries(query,d['query_classes'][ix],d['native_id'][ix])
        native.append(dict(pass_id=pid,storm=storms[i],**diag))
    if not np.isfinite(full).all() or not np.isfinite(observed).all():raise ValueError('Incomplete predictions')
    return dict(full=full,observed=observed,full_evaluation=evaluate(d,full,perpass=True),observed_evaluation=evaluate(d,observed),native=native_summary(native),rounding=rounding,fullcell_pooling_max_difference=maxdiff)

def authorize(execution,reference,receipt_path):
    """Check explicit authorization before even hashing the reference file."""
    receipt=read(receipt_path)
    if receipt.get('analysis_authorized') is not True or receipt.get('authorized_by_controller')!='01a1ced0-2b64-7093-af9e-fa992e6682ba':
        raise ValueError('Explicit controller authorization required before reference access')
    if receipt.get('model_selection_label_exposure_before_prediction_lock') is not False:
        raise ValueError('Invalid confirmation exposure boundary')
    if not isinstance(receipt.get('acquisition_QC_label_access'),bool):raise ValueError('Acquisition QC access must be declared separately')
    impl=implementation_lock();predpath=HERE/'CONFIRMATION_PREDICTIONS_LOCK.json';predlock=read(predpath);selection=read(HERE/'DEVELOPMENT_SELECTION.json')
    if predlock['status']!='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS' or predlock['new_confirmation_labels_read'] is not False:
        raise ValueError('Prediction lock not blind')
    expected=dict(predictions_lock_sha256=sha(predpath),selection_sha256=sha(HERE/'DEVELOPMENT_SELECTION.json'),analysis_implementation_lock_sha256=impl,
                  input_ready_sha256=sha(execution/'confirmation_inputs/READY.json'),source_manifest_sha256=sha(execution/'source/FINAL_MANIFEST.json'),source_plan_sha256=sha(execution/'source/PLAN.json'))
    for key,value in expected.items():
        if receipt.get(key)!=value or (key in predlock and predlock[key]!=value):raise ValueError('Authorization binding mismatch: '+key)
    if predlock['contract_hashes']!=contract_hashes() or selection['contract_hashes']!=contract_hashes():raise ValueError('Contract changed after freeze')
    for entry in predlock['predictions']:
        path=Path(entry['file'])
        if sha(path)!=entry['prediction_sha256'] or sha(path.with_suffix('.json'))!=entry['sidecar_sha256']:
            raise ValueError('Frozen prediction bytes changed')
    if receipt.get('reference_sha256')!=sha(reference):raise ValueError('Authorized reference fingerprint mismatch')
    return selection,predlock,receipt

def compute_statistics(d,cache,selection):
    """Pure computation, usable with synthetic/old exposed test fixtures."""
    def ensemble(config,epoch):
        parts=[cache[(config,s,epoch)] for s in SEEDS]
        p=np.mean([x['full'] for x in parts],axis=0);o=np.mean([x['observed'] for x in parts],axis=0)
        return dict(full=evaluate(d,p,perpass=True),observed=evaluate(d,o),calibration=calibration(d,p),observed_calibration=calibration(d,o))
    policies={(m,160 if m=='B0' else 40) for m in CONFIGS}|{(selection[r]['config'],selection[r]['epoch']) for r in ['baseline','candidate']}
    ensembles={(m,e):ensemble(m,e) for m,e in sorted(policies)}
    b,c=selection['baseline'],selection['candidate'];be=ensembles[(b['config'],b['epoch'])];ce=ensembles[(c['config'],c['epoch'])]
    primary=comparison(ce['full'],be['full'])
    mech=mechanism_family({m:ensembles[(m,40)]['full'] for m in ['C','D','E','I']})
    seeds=[]
    for seed in SEEDS:
        bv,cv=[cache[(x['config'],seed,x['epoch'])]['full_evaluation'] for x in [b,c]]
        ids,cg,bg=paired_values(cv,bv)
        seeds.append(dict(seed=seed,storm_ids=ids,storm_differences=(cg-bg).tolist(),candidate_G=float(cg.mean()),baseline_G=float(bg.mean()),
                          difference=bootstrap_difference(cg-bg),candidate_MSE=cv['macro']['cell_MSE'],baseline_MSE=bv['macro']['cell_MSE'],scope='Descriptive training-seed robustness, not additional independent storms'))
    _,cg,bg=paired_values(ce['observed'],be['observed'])
    accepted=primary['practical_gate']['all'];chosen=c if accepted else b
    table=[dict(config=m,epoch=e,tta='tta',G=v['full']['macro']['radial_G'],MSE=v['full']['macro']['cell_MSE'],observed_G=v['observed']['macro']['radial_G'],common_fixed_policy=e==(160 if m=='B0' else 40)) for (m,e),v in sorted(ensembles.items())]
    return dict(primary_comparison=primary,primary_evaluations=dict(baseline=be['full'],candidate=ce['full']),mechanism_family=mech,
                seed_robustness=seeds,policy_table=table,policy_evaluations={f'{m}_{e}':v for (m,e),v in ensembles.items()},
                observed_support_diagnostic=dict(candidate=ce['observed'],baseline=be['observed'],G_difference=bootstrap_difference(cg-bg),scope='Secondary within-cell query-support check; cannot replace primary fullcell G'),
                calibration=dict(candidate=ce['calibration'],baseline=be['calibration']),
                final_model_choice=dict(**chosen,seeds=SEEDS,ensemble='equal probability mean',candidate_adopted=accepted,rule='All three project adoption gates required; otherwise retain frozen development-selected Bstar'))

def pmw_diagnostic(d,cache,selection,entry):
    if entry['protocol_sha256']!=sha(HERE/'PMW_DIAGNOSTIC_SUPPLEMENT.json'):raise ValueError('PMW diagnostic protocol changed after prediction freeze')
    if entry['status']!='FROZEN_BLIND_PMW_DIAGNOSTIC':return entry
    path=Path(entry['file'])
    if sha(path)!=entry['prediction_sha256'] or sha(path.parent/'READY.json')!=entry['ready_sha256'] or sha(path.parent/'PLAN.json')!=entry['plan_sha256']:raise ValueError('Frozen PMW diagnostic changed')
    with np.load(path,allow_pickle=False) as z:
        pids=z['pass_id'];storms=z['storm'];prob=z['probability'];valid=z['feature_valid'];np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
    if len(set(pids))!=len(pids) or set(pids)!=set(d['pass_id']):raise ValueError('PMW diagnostic membership changed')
    common=np.zeros(len(d['tie']),bool);q=np.zeros((len(common),4));availability=[]
    radius=np.linalg.norm(d['xy'],axis=1)
    for i,pid in enumerate(pids):
        ix=np.flatnonzero(d['pass_id']==pid)
        if not (d['storm'][ix]==storms[i]).all():raise ValueError('PMW storm identity mismatch')
        cells=((d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32).astype(int)
        take=ix[valid[i].ravel()[cells]]
        ringcounts=[int(((radius[take]>=100*r)&((radius[take]<=500) if r==4 else (radius[take]<100*(r+1)))).sum()) for r in range(5)]
        keep=any(n>=10 for n in ringcounts)
        if keep:common[take]=True
        q[ix]=np.moveaxis(prob[i],0,-1).reshape(4225,4)[cells]
        availability.append(dict(pass_id=str(pid),storm=str(storms[i]),reference_cells=len(ix),common_cells=len(take),ring_counts=ringcounts,retained=keep,exclusion_reason=None if keep else 'No common-support radial ring with at least10 cells'))
    result=dict(status='COMPLETE_DESCRIPTIVE_PMW_DIAGNOSTIC',availability=availability,retained_cells=int(common.sum()),retained_passes=len(set(d['pass_id'][common])),retained_storms=len(set(d['storm'][common])),scope='Descriptive only; common support, no p-values or model reselection; not an upper bound. Primary complete-support IR evaluation unchanged.')
    if not common.any():result['status']='NO_ELIGIBLE_COMMON_SUPPORT';return result
    dd={k:v[common] for k,v in d.items()};pp=canonical_probability(q[common])
    result['PMW']=dict(metrics=evaluate(dd,pp,perpass=True),calibration=calibration(dd,pp))
    for role in ['candidate','baseline']:
        selected=selection[role];p=np.mean([cache[(selected['config'],s,selected['epoch'])]['full'] for s in SEEDS],axis=0)[common]
        result[role]=dict(policy=selected,metrics=evaluate(dd,p,perpass=True),calibration=calibration(dd,p))
    return result

def run(execution,reference,receipt_path,output):
    execution,reference,receipt_path,output=map(Path,[execution,reference,receipt_path,output])
    selection,predlock,receipt=authorize(execution,reference,receipt_path)
    if output.exists():
        old=read(output)
        if old['predictions_lock_sha256']!=sha(HERE/'CONFIRMATION_PREDICTIONS_LOCK.json') or old['reference_sha256']!=sha(reference) or old['unseal_receipt_sha256']!=sha(receipt_path):
            raise ValueError('Cannot replace confirmation analysis with changed inputs')
        return old
    if selection['candidate']['config']!='E' or selection['baseline']['config'] not in ['B0','C','D','I'] or selection['seeds']!=SEEDS:
        raise ValueError('Changed primary contrast')
    d=load_reference(reference);plan=read(execution/'source/PLAN.json')
    if set(d['storm'])!=set(predlock['storms']) or set(d['pass_id'])!=set(predlock['pass_ids']):raise ValueError('Reference differs from frozen blind membership')
    if set(d['storm'])&set(plan['excluded_storms']):raise ValueError('Previously exposed storm in fresh cohort')
    for sid in set(d['storm']):
        if len(set(d['pass_id'][d['storm']==sid]))>2:raise ValueError('More than two passes per storm')
    entries={(e['config'],e['seed'],e['epoch']):e for e in predlock['predictions']}
    expected={(e['config'],e['seed'],e['epoch']) for e in required_predictions(selection)}
    if set(entries)!=expected or len(entries)!=len(predlock['predictions']):raise ValueError('Missing/duplicate/unplanned predictions')
    cache={key:extract_entry(entries[key],d) for key in sorted(entries)}
    result=compute_statistics(d,cache,selection)
    result['external_PMW_diagnostic']=pmw_diagnostic(d,cache,selection,predlock['PMW_diagnostic'])
    result.update(status='COMPLETE_FIXED_CONFIRMATION_STATISTICS',UTC=datetime.now(timezone.utc).isoformat(),
                  contract_hashes=contract_hashes(),analysis_implementation_lock_sha256=sha(HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json'),
                  selection_sha256=sha(HERE/'DEVELOPMENT_SELECTION.json'),predictions_lock_sha256=sha(HERE/'CONFIRMATION_PREDICTIONS_LOCK.json'),
                  reference_sha256=sha(reference),unseal_receipt_sha256=sha(receipt_path),new_storms=len(set(d['storm'])),new_passes=len(set(d['pass_id'])),new_cells=len(d['tie']),
                  target40_storms_met=len(set(d['storm']))>=40,minimum20_storms_met=len(set(d['storm']))>=20,
                  primary_candidate='E',primary_comparator=selection['baseline']['config'],primary_prediction='Equal three-seed probability ensemble',
                  per_seed_policy_evaluations={'__'.join(map(str,key)):{k:v for k,v in value.items() if k not in ['full','observed']} for key,value in cache.items()},
                  scope='Storm-independent satellite-reference agreement on radar-observed eligible cells. Fullcell predictions average all within-cell queries while reference uses known observed queries. No independently validated off-swath or2km truth.',
                  reference_provenance='DPR-derived precipitation type stored in combined-product group; not direct GMI-label circularity inferred from group name.',
                  acquisition_QC_label_access=receipt['acquisition_QC_label_access'],model_selection_label_exposure_before_prediction_lock=False,post_freeze_analysis_label_access=True)
    save_once(output,result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--execution',type=Path,default=HERE.parent/'execution');ap.add_argument('--freeze-predictions',action='store_true');ap.add_argument('--reference',type=Path);ap.add_argument('--unseal-receipt',type=Path);ap.add_argument('--output',type=Path);args=ap.parse_args()
    if args.freeze_predictions:
        result=freeze_predictions(args.execution,args.output or HERE/'CONFIRMATION_PREDICTIONS_LOCK.json');print(result['status'])
    else:
        if not args.reference or not args.unseal_receipt:ap.error('Reference and controller unseal receipt required')
        result=run(args.execution,args.reference,args.unseal_receipt,args.output or HERE/'FINAL_STATISTICS.json')
        print(json.dumps({k:result[k] for k in ['status','primary_comparison','final_model_choice']},indent=2))

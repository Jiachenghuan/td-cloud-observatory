"""Deterministic exploratory trigger and separate descriptive J analysis.

The frozen primary analysis is imported read-only and never modified.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json
import numpy as np
from evaluation_core import read, sha, canonical_probability, evaluate, calibration, paired_values, bootstrap_difference
from select_development import SEEDS, save_once, development_prediction
from analyze_confirmation import authorize, load_reference, extract_entry

HERE=Path(__file__).resolve().parent
PROTOCOLS=['SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json','SPATIAL_EXPLORATION_ANALYSIS_PROTOCOL.json']
VERSIONS={'PMW_raw':'pmw_raw_prob','PMW_originalT':'pmw_originalT_prob','joint_raw':'joint_raw_prob','joint_originalT':'joint_originalT_prob','joint_newT':'prob'}

def now():return datetime.now(timezone.utc).isoformat()
def protocol_hashes():return {name:sha(HERE/name) for name in PROTOCOLS}

def verify_implementation():
    path=HERE/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json';lock=read(path)
    if lock['status']!='TESTED_FROZEN_EXPLORATORY_IMPLEMENTATION' or lock['code_sha256']!=sha(Path(__file__)) or lock['protocol_hashes']!=protocol_hashes():
        raise ValueError('Exploratory implementation/contract changed')
    if lock['primary_implementation_lock_sha256']!=sha(HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json'):
        raise ValueError('Primary analysis lock changed')
    primary=read(HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json')
    for name,digest in primary['code_hashes'].items():
        if sha(HERE/name)!=digest:raise ValueError('Primary numerical code changed')
    return sha(path)

def trigger_values(joint,base,selection):
    values=np.array([joint['radial_G'],base['radial_G'],joint['cell_MSE'],base['cell_MSE'],selection['candidate_score']['G'],selection['baseline_score']['G']])
    if not np.isfinite(values).all():raise ValueError('Nonfinite trigger metrics')
    gates=dict(teacher_G_not_worse=bool(values[0]<=values[1]+1e-8),teacher_MSE_not_worse=bool(values[2]<=values[3]+1e-8),
               core_E_G_not_better=bool(values[4]>=values[5]),core_E_development_guard_failed=not bool(selection['development_guard_passed']))
    gates['teacher_gate']=gates['teacher_G_not_worse'] and gates['teacher_MSE_not_worse']
    gates['development_gate']=gates['core_E_G_not_better'] or gates['core_E_development_guard_failed']
    return dict(values=dict(joint_newT_G=float(values[0]),PMW_calibrated_G=float(values[1]),joint_newT_MSE=float(values[2]),PMW_calibrated_MSE=float(values[3]),core_E_G=float(values[4]),Bstar_G=float(values[5]),teacher_tolerance=1e-8),gates=gates,trigger_J=bool(gates['teacher_gate'] and gates['development_gate']))

def reference_from_teacher(data):
    mask=data['D'];scene,y,x=np.nonzero(mask)
    return dict(Yclasses=canonical_probability(np.moveaxis(data['teacher_target'],1,-1)[mask]),
                storm=data['storm'][scene],pass_id=data['pass_id'][scene],tie=np.array([f'{data["pass_id"][i]}:{j*65+k}' for i,j,k in zip(scene,y,x)]),xy=np.stack([(x-32)*16,(y-32)*16],axis=1))

def decide(execution,output):
    execution,output=Path(execution),Path(output);impl=verify_implementation();selection_path=HERE/'DEVELOPMENT_SELECTION.json';selection=read(selection_path)
    if selection['candidate']['config']!='E' or selection['baseline']['config'] not in ['B0','C','D','I'] or selection['seeds']!=SEEDS or selection['new_confirmation_labels_read'] is not False:
        raise ValueError('Changed frozen core selection')
    teacher=execution/'teacher_spatial_probe';lockpath=teacher/'PSEUDO_LOCK.json'
    if output.exists():
        previous=read(output)
        if previous['selection_sha256']!=sha(selection_path) or previous['implementation_lock_sha256']!=impl or previous['protocol_hashes']!=protocol_hashes():raise ValueError('Frozen exploration decision input changed')
        for name,digest in previous['teacher_input_hashes'].items():
            if sha(execution/name)!=digest:raise ValueError('Frozen teacher artifact changed')
        return previous
    if not lockpath.exists():
        failure=read(teacher/'RESULT.json')
        if failure.get('status') not in ['INCOMPLETE_BUDGET_FAILURE','INCOMPLETE_INTEGRITY_FAILURE']:
            raise ValueError('Teacher not yet complete; no partial trigger evaluation')
        result=dict(status='SPATIAL_TEACHER_INCOMPLETE_NO_J',UTC=now(),selection_sha256=sha(selection_path),implementation_lock_sha256=impl,protocol_hashes=protocol_hashes(),teacher_input_hashes={'teacher_spatial_probe/RESULT.json':sha(teacher/'RESULT.json')},trigger_J=False,scientific_trigger_evaluated=False,operational_failure=failure,new_confirmation_labels_read=False)
        save_once(output,result);return result
    lock=read(lockpath);protocol=read(HERE/PROTOCOLS[0]);basepath=execution/'teacher/PSEUDO.npz';baselock=read(execution/'teacher/PSEUDO_LOCK.json')
    if lock['status']!='READY_CROSSFITTED_SPATIAL_RESIDUAL' or lock['complete_folds']!=5 or lock['epochs']!=50 or lock['new_confirmation_labels_read'] is not False:raise ValueError('Incomplete spatial teacher')
    if lock['protocol_sha256']!=sha(HERE/PROTOCOLS[0]) or lock['base_teacher_lock_sha256']!=sha(execution/'teacher/PSEUDO_LOCK.json'):raise ValueError('Spatial teacher protocol/base mismatch')
    if lock['file_sha256']!=sha(teacher/'PSEUDO.npz') or baselock['file_sha256']!=sha(basepath):raise ValueError('Teacher probability hash mismatch')
    if protocol['base_teacher']['lock_sha256']!=sha(execution/'teacher/PSEUDO_LOCK.json') or protocol['base_teacher']['probability_sha256']!=sha(basepath):raise ValueError('Original teacher changed')
    if lock['training_lock_sha256']!=sha(teacher/'TEACHER_TRAINING_LOCK.json'):raise ValueError('Training lock mismatch')
    with np.load(teacher/'PSEUDO.npz',allow_pickle=False) as z:new={k:z[k].copy() for k in z.files}
    with np.load(basepath,allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
    for key in ['D','extension','feature_valid','teacher_target','storm','pass_id','class_order']:np.testing.assert_array_equal(new[key],old[key])
    np.testing.assert_allclose(new['pmw_raw_prob'],old['uncalibrated_prob'],rtol=0,atol=2e-6)
    np.testing.assert_allclose(new['pmw_originalT_prob'],old['prob'],rtol=0,atol=2e-6)
    hashes={f'teacher_spatial_probe/{name}':sha(teacher/name) for name in ['PSEUDO_LOCK.json','PSEUDO.npz','TEACHER_TRAINING_LOCK.json']}
    hashes.update({'teacher/PSEUDO_LOCK.json':sha(execution/'teacher/PSEUDO_LOCK.json'),'teacher/PSEUDO.npz':sha(basepath)})
    partitions=[]
    for fold,base in enumerate(baselock['models']):
        partpath=teacher/f'TEACHER_fold{fold}.json';part=read(partpath)
        for name in ['fit_storms','calibration_storms','heldout_storms']:np.testing.assert_array_equal(part[name],base[name])
        if sha(teacher/f'TEACHER_fold{fold}.pt')!=part['checkpoint_sha256']:raise ValueError('Spatial checkpoint mismatch')
        if sha(execution/'teacher'/f'TEACHER_fold{fold}.pt')!=base['checkpoint_sha256']:raise ValueError('Frozen PMW checkpoint modified')
        hashes[f'teacher_spatial_probe/TEACHER_fold{fold}.json']=sha(partpath);hashes[f'teacher_spatial_probe/TEACHER_fold{fold}.pt']=part['checkpoint_sha256']
        partitions.append(dict(fold=fold,fit_storms=len(part['fit_storms']),calibration_storms=len(part['calibration_storms']),heldout_storms=len(part['heldout_storms']),temperature=part['temperature']))
    d=reference_from_teacher(old);mask=old['D'];versions={}
    for name,key in VERSIONS.items():
        values=canonical_probability(np.moveaxis(new[key],1,-1))
        versions[name]=dict(metrics=evaluate(d,values[mask],perpass=True),calibration=calibration(d,values[mask]))
    # Trigger comparator is exact original calibrated PMW artifact, not its copied replay.
    base_ev=evaluate(d,np.moveaxis(old['prob'],1,-1)[mask]);joint_ev=versions['joint_newT']['metrics']
    gates=trigger_values(joint_ev['macro'],base_ev['macro'],selection)
    differences=[]
    for i in range(len(old['storm'])):
        for support in ['D','extension']:
            take=old[support][i]
            residual=new['residual_logits'][i][:,take]
            if not np.isfinite(residual).all():raise ValueError('Nonfinite saved residual')
            differences.append(dict(storm=str(old['storm'][i]),pass_id=str(old['pass_id'][i]),support=support,cells=int(take.sum()),residual_mean_abs=float(np.abs(residual).mean()),residual_max_abs=float(np.abs(residual).max()),raw_probability_mean_abs_change=float(np.abs(new['joint_raw_prob'][i][:,take]-new['pmw_raw_prob'][i][:,take]).mean()),originalT_probability_mean_abs_change=float(np.abs(new['joint_originalT_prob'][i][:,take]-new['pmw_originalT_prob'][i][:,take]).mean()),newT_probability_mean_abs_change=float(np.abs(new['prob'][i][:,take]-new['pmw_originalT_prob'][i][:,take]).mean())))
    result=dict(status='COMPLETE_SPATIAL_TRIGGER_EVALUATION',UTC=now(),selection_sha256=sha(selection_path),implementation_lock_sha256=impl,protocol_hashes=protocol_hashes(),teacher_input_hashes=hashes,
                **gates,scientific_trigger_evaluated=True,probability_versions=versions,original_PMW_comparator=base_ev,partitions=partitions,residual_change_perpass=differences,
                J_policy=dict(config='J',epoch=40,tta='tta',seeds=SEEDS),J_required_development_predictions=[dict(config='J',seed=s,epoch=40,tta='tta') for s in SEEDS] if gates['trigger_J'] else [],
                J_required_confirmation_predictions=[dict(config='J',seed=s,epoch=40,tta='tta') for s in SEEDS] if gates['trigger_J'] else [],
                OOF_scope='Reused original107 architecture-exploration evidence; target-storm fit/cal exclusion remains strict, not a new independent teacher validation.',
                primary_selection_or_family_changed=False,new_confirmation_labels_read=False)
    save_once(output,result);return result

def descriptive_pair(candidate,baseline):
    ids,c,b=paired_values(candidate,baseline);_,cm,bm=paired_values(candidate,baseline,'cell_MSE');_,cc,bc=paired_values(candidate,baseline,'soft_CE')
    return dict(storms=ids,n_storms=len(ids),candidate_G=float(c.mean()),comparator_G=float(b.mean()),G_difference=bootstrap_difference(c-b),storm_G_differences=(c-b).tolist(),
                relative_G_reduction=float(1-c.mean()/b.mean()) if b.mean()>0 else None,candidate_MSE=float(cm.mean()),comparator_MSE=float(bm.mean()),MSE_ratio=float(cm.mean()/bm.mean()) if bm.mean()>0 else None,
                MSE_difference=bootstrap_difference(cm-bm),soft_CE_difference=bootstrap_difference(cc-bc),
                class_MSE_difference=(np.array(candidate['macro']['class_MSE'])-np.array(baseline['macro']['class_MSE'])).tolist(),
                radial_class_MAE_difference=(np.array(candidate['macro']['radial_class_MAE'])-np.array(baseline['macro']['radial_class_MAE'])).tolist(),
                scope='Exploratory descriptive paired-storm marginal intervals, not simultaneous or selection-adjusted; no p-value, adoption or superiority declaration')

def development(execution,output):
    execution,output=Path(execution),Path(output);impl=verify_implementation();decision=read(HERE/'SPATIAL_EXPLORATION_DECISION.json');selection=read(HERE/'DEVELOPMENT_SELECTION.json')
    if decision['trigger_J'] is not True:raise ValueError('J not triggered')
    if decision['selection_sha256']!=sha(HERE/'DEVELOPMENT_SELECTION.json'):raise ValueError('Selection changed')
    bank=execution/'development_bank';readysha=sha(bank/'READY.json')
    if readysha!=selection['development_ready_sha256'] or sha(bank/'ROWS.npz')!=selection['rows_sha256']:raise ValueError('Development inputs changed')
    with np.load(bank/'ROWS.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','tie','xy']}
    full=[];observed=[];entries=[];seeds=[]
    for seed in SEEDS:
        path=execution/'development_predictions/J'/f'seed{seed}'/'PRED_epoch40.npz';p,o,entry=development_prediction(path,d,readysha)
        if (entry['config'],entry['seed'],entry['epoch'])!=('J',seed,40):raise ValueError('Wrong J development policy')
        if entry['checkpoint_sha256']!=sha(execution/'models/J'/f'seed{seed}'/'MODEL_epoch40.pt'):raise ValueError('J model mismatch')
        full.append(p);observed.append(o);entries.append(entry);seeds.append(dict(seed=seed,full=evaluate(d,p,perpass=True),observed=evaluate(d,o)))
    p=np.mean(full,axis=0);o=np.mean(observed,axis=0);ev=evaluate(d,p,perpass=True);obs=evaluate(d,o)
    b=selection['baseline'];comparators={'E40':selection['policy_evaluations']['E_40']['full'],'Bstar':selection['policy_evaluations'][f'{b["config"]}_{b["epoch"]}']['full']}
    result=dict(status='COMPLETE_FIXED_J40_EXPOSED_DEVELOPMENT_REPORT',UTC=now(),decision_sha256=sha(HERE/'SPATIAL_EXPLORATION_DECISION.json'),selection_sha256=sha(HERE/'DEVELOPMENT_SELECTION.json'),implementation_lock_sha256=impl,
                prediction_manifest=entries,evaluation=ev,observed_evaluation=obs,calibration=calibration(d,p),comparisons={name:descriptive_pair(ev,v) for name,v in comparators.items()},seed_evaluations=seeds,
                selection_performed=False,fresh_inference_required_regardless_of_development_scores=True,new_confirmation_labels_read=False)
    if output.exists():
        old=read(output)
        for key in ['decision_sha256','selection_sha256','implementation_lock_sha256','prediction_manifest']:
            if old[key]!=result[key]:raise ValueError('Cannot change frozen J development report')
        return old
    save_once(output,result);return result

def freeze_predictions(execution,output):
    execution,output=Path(execution),Path(output);impl=verify_implementation();decisionpath=HERE/'SPATIAL_EXPLORATION_DECISION.json';decision=read(decisionpath)
    corepath=HERE/'CONFIRMATION_PREDICTIONS_LOCK.json';core=read(corepath);selectionpath=HERE/'DEVELOPMENT_SELECTION.json'
    if decision['selection_sha256']!=sha(selectionpath) or core['selection_sha256']!=sha(selectionpath):raise ValueError('Core/secondary selection mismatch')
    if decision['implementation_lock_sha256']!=impl or decision['protocol_hashes']!=protocol_hashes():raise ValueError('Exploration decision changed')
    if core['status']!='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS' or core['new_confirmation_labels_read'] is not False:raise ValueError('Core predictions not blind/frozen')
    result=dict(status='NOT_TRIGGERED_FROZEN' if not decision['trigger_J'] else 'ALL_REQUIRED_J_PREDICTIONS_FROZEN',UTC=now(),core_predictions_lock_sha256=sha(corepath),selection_sha256=sha(selectionpath),decision_sha256=sha(decisionpath),
                implementation_lock_sha256=impl,protocol_hashes=protocol_hashes(),trigger_J=decision['trigger_J'],decision_status=decision['status'],predictions=[],new_confirmation_labels_read=False)
    if decision['trigger_J']:
        dev=development(execution,HERE/'SPATIAL_EXPLORATION_DEVELOPMENT.json');result['J_development_report_sha256']=sha(HERE/'SPATIAL_EXPLORATION_DEVELOPMENT.json')
        for seed in SEEDS:
            path=execution/'confirmation_predictions/J'/f'seed{seed}'/'PRED_epoch40.npz';report=read(path.with_suffix('.json'))
            if report['status']!='COMPLETE_BLIND_IR_ONLY_PREDICTION' or report['new_reference_or_support_read'] is not False:raise ValueError('J prediction was not blind')
            if (report['config'],report['seed'],report['epoch'])!=('J',seed,40) or report['D4_transforms']!=8:raise ValueError('Wrong J inference policy')
            if report['input_ready_sha256']!=core['input_ready_sha256'] or report['prediction_sha256']!=sha(path):raise ValueError('J input/prediction binding mismatch')
            if report['checkpoint_sha256']!=sha(execution/'models/J'/f'seed{seed}'/'MODEL_epoch40.pt'):raise ValueError('J checkpoint changed')
            with np.load(path,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['pass_id'],core['pass_ids']);np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
                if set(z['storm'])!=set(core['storms']) or z['fine_prob'].shape!=(len(core['pass_ids']),4,260,260) or z['full_prob'].shape!=(len(core['pass_ids']),4,65,65):raise ValueError('J blind membership/shape mismatch')
            result['predictions'].append(dict(config='J',seed=seed,epoch=40,tta='tta',file=str(path.resolve()),prediction_sha256=sha(path),sidecar_sha256=sha(path.with_suffix('.json')),checkpoint_sha256=report['checkpoint_sha256'],input_ready_sha256=report['input_ready_sha256'],predictor_sha256=report['predictor_sha256'],new_reference_or_support_read=False))
    if output.exists():
        old=read(output)
        if {k:v for k,v in old.items() if k!='UTC'}!={k:v for k,v in result.items() if k!='UTC'}:raise ValueError('Cannot overwrite frozen exploratory prediction lock')
        return old
    save_once(output,result);return result

def authorize_secondary(receipt_path):
    receipt=read(receipt_path);impl=verify_implementation();lockpath=HERE/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json';lock=read(lockpath)
    if receipt.get('analysis_authorized') is not True or receipt.get('authorized_by_controller')!='01a1ced0-2b64-7093-af9e-fa992e6682ba' or receipt.get('spatial_exploration_analysis_authorized') is not True:
        raise ValueError('Separate controller authorization required for exploratory analysis')
    expected=dict(spatial_exploration_predictions_lock_sha256=sha(lockpath),spatial_exploration_implementation_lock_sha256=impl,spatial_exploration_decision_sha256=sha(HERE/'SPATIAL_EXPLORATION_DECISION.json'))
    for key,value in expected.items():
        if receipt.get(key)!=value:raise ValueError('Secondary authorization mismatch: '+key)
    if lock['core_predictions_lock_sha256']!=sha(HERE/'CONFIRMATION_PREDICTIONS_LOCK.json') or lock['selection_sha256']!=sha(HERE/'DEVELOPMENT_SELECTION.json') or lock['implementation_lock_sha256']!=impl or lock['protocol_hashes']!=protocol_hashes() or lock['decision_sha256']!=expected['spatial_exploration_decision_sha256']:
        raise ValueError('Secondary lock binding mismatch')
    for entry in lock['predictions']:
        path=Path(entry['file'])
        if sha(path)!=entry['prediction_sha256'] or sha(path.with_suffix('.json'))!=entry['sidecar_sha256']:raise ValueError('Frozen J prediction changed')
    return lock

def run(execution,reference,receipt_path,output):
    execution,reference,receipt_path,output=map(Path,[execution,reference,receipt_path,output]);lock=authorize_secondary(receipt_path)
    if not lock['trigger_J']:
        result=dict(status='NO_J_ANALYSIS_NOT_TRIGGERED',decision_status=lock['decision_status'],decision_sha256=lock['decision_sha256'],companion_lock_sha256=sha(HERE/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json'),new_confirmation_reference_read=False)
        if not output.exists():save_once(output,result)
        return result
    selection,core,receipt=authorize(execution,reference,receipt_path)
    if output.exists():
        previous=read(output)
        if previous['reference_sha256']!=sha(reference) or previous['companion_lock_sha256']!=sha(HERE/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json') or previous['unseal_receipt_sha256']!=sha(receipt_path):raise ValueError('Exploratory result input changed')
        return previous
    d=load_reference(reference)
    if set(d['storm'])!=set(core['storms']) or set(d['pass_id'])!=set(core['pass_ids']):raise ValueError('Fresh reference membership mismatch')
    if len(lock['predictions'])!=3 or {e['seed'] for e in lock['predictions']}!=set(SEEDS):raise ValueError('Incomplete J ensemble')
    entries={(e['config'],e['seed'],e['epoch']):e for e in core['predictions']+lock['predictions']};base=selection['baseline']
    policies=[('J',40),('E',40),(base['config'],base['epoch'])];needed={(m,s,e) for m,e in policies for s in SEEDS}
    cache={key:extract_entry(entries[key],d) for key in sorted(needed)};evaluations={};seed_results=[]
    for m,e in set(policies):
        p=np.mean([cache[(m,s,e)]['full'] for s in SEEDS],axis=0);o=np.mean([cache[(m,s,e)]['observed'] for s in SEEDS],axis=0)
        evaluations[(m,e)]=dict(full=evaluate(d,p,perpass=True),observed=evaluate(d,o),calibration=calibration(d,p))
    joint=evaluations[('J',40)];comparators={'E40':evaluations[('E',40)],'Bstar':evaluations[(base['config'],base['epoch'])]}
    for s in SEEDS:
        j=cache[('J',s,40)]['full_evaluation']
        seed_results.append(dict(seed=s,J=j,comparisons={name:descriptive_pair(j,cache[(m,s,e)]['full_evaluation']) for name,m,e in [('E40','E',40),('Bstar',base['config'],base['epoch'])]}))
    result=dict(status='COMPLETE_EXPLORATORY_J40_STATISTICS',UTC=now(),companion_lock_sha256=sha(HERE/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json'),reference_sha256=sha(reference),unseal_receipt_sha256=sha(receipt_path),
                implementation_lock_sha256=verify_implementation(),decision_sha256=lock['decision_sha256'],primary_analysis_unchanged=True,
                comparisons={name:descriptive_pair(joint['full'],v['full']) for name,v in comparators.items()},observed_support_comparisons={name:descriptive_pair(joint['observed'],v['observed']) for name,v in comparators.items()},
                policy_evaluations={f'{m}_{e}':v for (m,e),v in evaluations.items()},seed_robustness=seed_results,
                new_storms=len(set(d['storm'])),new_passes=len(set(d['pass_id'])),new_cells=len(d['tie']),
                inference_status='Secondary hypothesis-generating comparison after reused-OOF teacher architecture exploration. Marginal intervals are not multiplicity-adjusted superiority evidence; no change to primary adoption decision.',post_authorization_new_reference_read=True)
    save_once(output,result);return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['decide','development','freeze-predictions','analyze']);parser.add_argument('--execution',type=Path,default=HERE.parent/'execution');parser.add_argument('--reference',type=Path);parser.add_argument('--unseal-receipt',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.stage=='decide':result=decide(args.execution,args.output or HERE/'SPATIAL_EXPLORATION_DECISION.json')
    elif args.stage=='development':result=development(args.execution,args.output or HERE/'SPATIAL_EXPLORATION_DEVELOPMENT.json')
    elif args.stage=='freeze-predictions':result=freeze_predictions(args.execution,args.output or HERE/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json')
    else:
        if not args.reference or not args.unseal_receipt:parser.error('Reference and controller authorization required')
        result=run(args.execution,args.reference,args.unseal_receipt,args.output or HERE/'SPATIAL_EXPLORATION_STATISTICS.json')
    print(json.dumps({key:result[key] for key in ['status','trigger_J','values','gates'] if key in result},indent=2))

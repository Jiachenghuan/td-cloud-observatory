"""Synthetic exploratory decision/authorization tests; no fresh data access."""
import json, shutil, tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import analyze_spatial_exploration as s
import analyze_confirmation as primary
import select_development as core_selection
from evaluation_core import read, sha, evaluate

HERE=Path(__file__).resolve().parent
def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8')
def impl(design):
    put(design/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json',dict(status='TESTED_FROZEN_EXPLORATORY_IMPLEMENTATION',code_sha256=sha(Path(s.__file__)),protocol_hashes=s.protocol_hashes(),primary_implementation_lock_sha256=sha(design/'ANALYSIS_IMPLEMENTATION_LOCK.json'),synthetic_fixture_only=True))

def triggered_pipeline():
    with tempfile.TemporaryDirectory(dir=HERE,prefix='synthetic_J_pipeline_') as folder:
        base=Path(folder);design=base/'design';ex=base/'execution';design.mkdir()
        s.HERE=design;primary.HERE=design;core_selection.HERE=design
        try:
            names=['ANALYSIS_IMPLEMENTATION_LOCK.json']+primary.CODE_FILES+core_selection.CONTRACTS+s.PROTOCOLS
            for name in names:shutil.copy2(HERE/name,design/name)
            impl(design)
            def data(prefix):
                pids=[prefix+str(i) for i in range(3)];storms=[prefix+'storm'+str(i) for i in range(3)]
                classes=np.tile(np.arange(64)%4,(30,1));native=np.arange(1920).reshape(30,64)
                return dict(Yclasses=np.tile([.25]*4,(30,1)),storm=np.repeat(storms,10),pass_id=np.repeat(pids,10),tie=np.array([f'{p}:{j}' for p in pids for j in range(10)]),xy=np.tile(np.array([[16*j,0] for j in range(-5,5)]),(3,1)),query_classes=classes,native_id=native)
            dev,fresh=data('dev'),data('new');bank=ex/'development_bank';bank.mkdir(parents=True)
            np.savez_compressed(bank/'ROWS.npz',**dev);put(bank/'READY.json',dict(synthetic_fixture_only=True))
            factors=dict(B0=1.,C=.9,D=.8,I=.7,E=.6,J=.5)
            vectors={m:np.array([.25]*4)+np.array([-.1,.1,0,0])*f for m,f in factors.items()}
            choice=dict(candidate=dict(config='E',epoch=40,tta='tta'),baseline=dict(config='I',epoch=40,tta='tta'),seeds=s.SEEDS,contract_hashes=core_selection.contract_hashes(),development_ready_sha256=sha(bank/'READY.json'),rows_sha256=sha(bank/'ROWS.npz'),policy_evaluations={f'{m}_40':dict(full=evaluate(dev,np.tile(vectors[m],(30,1)))) for m in ['E','I']})
            put(design/'DEVELOPMENT_SELECTION.json',choice)
            put(design/'SPATIAL_EXPLORATION_DECISION.json',dict(status='COMPLETE_SPATIAL_TRIGGER_EVALUATION',trigger_J=True,selection_sha256=sha(design/'DEVELOPMENT_SELECTION.json'),implementation_lock_sha256=sha(design/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json'),protocol_hashes=s.protocol_hashes(),synthetic_fixture_only=True))
            inputs=ex/'confirmation_inputs';inputs.mkdir();put(inputs/'READY.json',dict(synthetic_fixture_only=True))
            source=ex/'source';source.mkdir();put(source/'FINAL_MANIFEST.json',dict(synthetic_fixture_only=True));put(source/'PLAN.json',dict(excluded_storms=sorted(set(dev['storm']))))
            pids=[f'new{i}' for i in range(3)];storms=[f'newstorm{i}' for i in range(3)];entries=[]
            for m in factors:
                for seed in s.SEEDS:
                    epoch=160 if m=='B0' else 40;model=ex/'models'/m/f'seed{seed}'/f'MODEL_epoch{epoch}.pt';model.parent.mkdir(parents=True,exist_ok=True);model.write_text(f'SYNTHETIC_{m}_{seed}')
                    path=ex/'confirmation_predictions'/m/f'seed{seed}'/f'PRED_epoch{epoch}.npz';path.parent.mkdir(parents=True,exist_ok=True)
                    fine=np.broadcast_to(vectors[m][None,:,None,None],(3,4,260,260)).astype(np.float32).copy()
                    np.savez_compressed(path,fine_prob=fine,full_prob=fine.reshape(3,4,65,4,65,4).mean((3,5)),pass_id=pids,storm=storms,class_order=[0,1,2,4])
                    receipt=dict(status='COMPLETE_BLIND_IR_ONLY_PREDICTION',config=m,seed=seed,epoch=epoch,D4_transforms=8,new_reference_or_support_read=False,prediction_sha256=sha(path),checkpoint_sha256=sha(model),input_ready_sha256=sha(inputs/'READY.json'),predictor_sha256='synthetic')
                    put(path.with_suffix('.json'),receipt)
                    if m!='J':entries.append(dict(config=m,seed=seed,epoch=epoch,file=str(path),prediction_sha256=sha(path),sidecar_sha256=sha(path.with_suffix('.json'))))
                    else:
                        path=ex/'development_predictions/J'/f'seed{seed}'/'PRED_epoch40.npz';path.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(path,tta_full=np.tile(vectors[m],(30,1)),tta_observed=np.tile(vectors[m],(30,1)),**{k:dev[k] for k in ['storm','pass_id','tie','xy']},class_order=[0,1,2,4])
                        put(path.with_suffix('.json'),dict(status='COMPLETE',config=m,seed=seed,epoch=40,prediction_sha256=sha(path),bank_ready_sha256=sha(bank/'READY.json'),checkpoint_sha256=sha(model),new_confirmation_labels_read=False))
            core=dict(status='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS',new_confirmation_labels_read=False,selection_sha256=sha(design/'DEVELOPMENT_SELECTION.json'),analysis_implementation_lock_sha256=sha(design/'ANALYSIS_IMPLEMENTATION_LOCK.json'),input_ready_sha256=sha(inputs/'READY.json'),source_manifest_sha256=sha(source/'FINAL_MANIFEST.json'),source_plan_sha256=sha(source/'PLAN.json'),contract_hashes=core_selection.contract_hashes(),predictions=entries,pass_ids=pids,storms=storms)
            put(design/'CONFIRMATION_PREDICTIONS_LOCK.json',core)
            companion=s.freeze_predictions(ex,design/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json');assert len(companion['predictions'])==3
            refpath=base/'SYNTHETIC_REFERENCE.npz';np.savez_compressed(refpath,**fresh)
            receipt=dict(analysis_authorized=True,authorized_by_controller='01a1ced0-2b64-7093-af9e-fa992e6682ba',model_selection_label_exposure_before_prediction_lock=False,acquisition_QC_label_access=True,reference_sha256=sha(refpath),predictions_lock_sha256=sha(design/'CONFIRMATION_PREDICTIONS_LOCK.json'),spatial_exploration_analysis_authorized=True,spatial_exploration_predictions_lock_sha256=sha(design/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json'),spatial_exploration_implementation_lock_sha256=sha(design/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json'),spatial_exploration_decision_sha256=sha(design/'SPATIAL_EXPLORATION_DECISION.json'),synthetic_fixture_only=True)
            receipt.update({k:core[k] for k in ['selection_sha256','analysis_implementation_lock_sha256','input_ready_sha256','source_manifest_sha256','source_plan_sha256']})
            auth=base/'SYNTHETIC_AUTH.json';put(auth,receipt)
            result=s.run(ex,refpath,auth,design/'SYNTHETIC_STATS.json')
            assert result['status']=='COMPLETE_EXPLORATORY_J40_STATISTICS' and set(result['comparisons'])=={'E40','Bstar'}
            assert result['comparisons']['E40']['G_difference']['CI95'][1]<0 and result['new_storms']==3
            serialized=json.dumps(result);assert 'p_value' not in serialized and 'practical_gate' not in serialized and 'statistical_superiority' not in serialized
            assert s.run(ex,refpath,auth,design/'SYNTHETIC_STATS.json')==result
        finally:s.HERE=HERE;primary.HERE=HERE;core_selection.HERE=HERE

def main():
    choice=dict(candidate_score=dict(G=.11),baseline_score=dict(G=.1),development_guard_passed=True)
    base=dict(radial_G=.1,cell_MSE=.1)
    assert s.trigger_values(base,base,choice)['trigger_J']
    assert s.trigger_values(dict(radial_G=.1+1e-8,cell_MSE=.1+1e-8),base,choice)['trigger_J']
    assert not s.trigger_values(dict(radial_G=.1+2e-8,cell_MSE=.1),base,choice)['trigger_J']
    better=dict(candidate_score=dict(G=.09),baseline_score=dict(G=.1),development_guard_passed=True)
    assert not s.trigger_values(base,base,better)['trigger_J']
    better['development_guard_passed']=False;assert s.trigger_values(base,base,better)['trigger_J']
    try:s.trigger_values(dict(radial_G=float('nan'),cell_MSE=.1),base,choice);raise AssertionError('Nonfinite trigger accepted')
    except ValueError:pass
    with tempfile.TemporaryDirectory(dir=HERE,prefix='synthetic_spatial_') as folder:
        temp=Path(folder);design=temp/'design';execution=temp/'execution';design.mkdir();s.HERE=design
        try:
            for name in ['ANALYSIS_IMPLEMENTATION_LOCK.json','evaluation_core.py','reference_operators.py','select_development.py','analyze_confirmation.py']+s.PROTOCOLS:shutil.copy2(HERE/name,design/name)
            original=execution/'teacher';joint=execution/'teacher_spatial_probe';original.mkdir(parents=True);joint.mkdir()
            shape=(5,4,65,65);q=np.broadcast_to(np.array([.2,.3,.25,.25])[None,:,None,None],shape).copy();p=np.broadcast_to(np.array([.22,.28,.25,.25])[None,:,None,None],shape).copy()
            D=np.zeros((5,65,65),bool);D[:,32,27:37]=True;E=np.zeros_like(D);E[:,20,20:30]=True;V=D|E
            targets=np.zeros(shape);targets[:]=.25
            identities=dict(D=D,extension=E,feature_valid=V,teacher_target=targets,storm=np.array([f's{i}' for i in range(5)]),pass_id=np.array([f'p{i}' for i in range(5)]),class_order=[0,1,2,4])
            np.savez_compressed(original/'PSEUDO.npz',prob=q,uncalibrated_prob=q,**identities)
            models=[]
            for fold in range(5):
                ids=[i for i in range(5) if i!=fold];part=dict(fold=fold,fit_storms=[f's{i}' for i in ids[:2]],calibration_storms=[f's{i}' for i in ids[2:]],heldout_storms=[f's{fold}'],temperature=1.)
                model=original/f'TEACHER_fold{fold}.pt';model.write_text(f'SYNTHETIC_BASE_{fold}');part['checkpoint_sha256']=sha(model);models.append(part)
                model=joint/f'TEACHER_fold{fold}.pt';model.write_text(f'SYNTHETIC_SPATIAL_{fold}');put(joint/f'TEACHER_fold{fold}.json',dict(part,checkpoint_sha256=sha(model)))
            put(original/'PSEUDO_LOCK.json',dict(file_sha256=sha(original/'PSEUDO.npz'),models=models))
            protocol=read(design/s.PROTOCOLS[0]);protocol['base_teacher']['lock_sha256']=sha(original/'PSEUDO_LOCK.json');protocol['base_teacher']['probability_sha256']=sha(original/'PSEUDO.npz');put(design/s.PROTOCOLS[0],protocol)
            np.savez_compressed(joint/'PSEUDO.npz',prob=p,joint_raw_prob=p,joint_originalT_prob=p,pmw_raw_prob=q,pmw_originalT_prob=q,residual_logits=np.ones(shape)*.01,**identities)
            put(joint/'TEACHER_TRAINING_LOCK.json',dict(synthetic_fixture_only=True))
            put(joint/'PSEUDO_LOCK.json',dict(status='READY_CROSSFITTED_SPATIAL_RESIDUAL',complete_folds=5,epochs=50,new_confirmation_labels_read=False,protocol_sha256=sha(design/s.PROTOCOLS[0]),base_teacher_lock_sha256=sha(original/'PSEUDO_LOCK.json'),file_sha256=sha(joint/'PSEUDO.npz'),training_lock_sha256=sha(joint/'TEACHER_TRAINING_LOCK.json')))
            selection=dict(choice,candidate=dict(config='E',epoch=40,tta='tta'),baseline=dict(config='I',epoch=40,tta='tta'),seeds=s.SEEDS,new_confirmation_labels_read=False)
            put(design/'DEVELOPMENT_SELECTION.json',selection);impl(design)
            decision=s.decide(execution,design/'SPATIAL_EXPLORATION_DECISION.json')
            assert decision['trigger_J'] and len(decision['probability_versions'])==5
            assert s.decide(execution,design/'SPATIAL_EXPLORATION_DECISION.json')==decision
            # Same complete artifacts, a separately frozen synthetic core E winner: no J.
            selection['candidate_score']['G']=.09;put(design/'DEVELOPMENT_SELECTION.json',selection)
            old=(design/'SPATIAL_EXPLORATION_DECISION.json');old.rename(design/'SYNTHETIC_FIRST_DECISION.json')
            decision=s.decide(execution,old);assert not decision['trigger_J'] and decision['gates']['teacher_gate']
            put(design/'CONFIRMATION_PREDICTIONS_LOCK.json',dict(status='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS',selection_sha256=sha(design/'DEVELOPMENT_SELECTION.json'),new_confirmation_labels_read=False))
            companion=s.freeze_predictions(execution,design/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json');assert companion['status']=='NOT_TRIGGERED_FROZEN'
            receipt=temp/'SYNTHETIC_AUTH.json';put(receipt,{})
            try:s.run(execution,temp/'NONEXISTENT_REFERENCE.npz',receipt,design/'OUT.json');raise AssertionError('Unauthorized secondary accepted')
            except ValueError as exc:assert 'authorization required' in str(exc)
            put(receipt,dict(synthetic_fixture_only=True,analysis_authorized=True,authorized_by_controller='01a1ced0-2b64-7093-af9e-fa992e6682ba',spatial_exploration_analysis_authorized=True,spatial_exploration_predictions_lock_sha256=sha(design/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json'),spatial_exploration_implementation_lock_sha256=sha(design/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json'),spatial_exploration_decision_sha256=sha(old)))
            absent=s.run(execution,temp/'NONEXISTENT_REFERENCE.npz',receipt,design/'OUT.json');assert absent['new_confirmation_reference_read'] is False
            # A saved teacher array change is rejected even on decision replay.
            with (joint/'PSEUDO.npz').open('ab') as stream:stream.write(b'changed')
            try:s.decide(execution,old);raise AssertionError('Teacher tampering accepted')
            except ValueError:pass
        finally:s.HERE=HERE
    def metric(g):return dict(macro=dict(class_MSE=[.1]*4,radial_class_MAE=[.1]*4),perstorm=[dict(storm=f's{i}',radial_G=g+i*.001,cell_MSE=.01,soft_CE=.2) for i in range(3)])
    pair=s.descriptive_pair(metric(.08),metric(.1));assert pair['G_difference']['CI95'][1]<0
    serialized=json.dumps(pair).lower();assert 'p_value' not in serialized and 'practical_gate' not in serialized and 'statistical_superiority' not in serialized
    triggered_pipeline()
    report=dict(status='PASS',UTC=datetime.now(timezone.utc).isoformat(),checks=['Exact trigger conjunction and1e-8boundary including MSE guard','All five teacher versions and identical-support/split/hash audit','Complete teacher trigger and immutable decision replay','Untriggered companion freeze and zero reference IO','Unauthorized secondary rejected before reference IO','Changed teacher artifacts rejected','Descriptive pairedCI without p-values or adoption flags','Triggered three-seed J development, companion lock, hash-authorized fresh synthetic analysis and replay'],new_confirmation_labels_read=False,all_confirmation_fixtures_synthetic=True,code_sha256=sha(Path(s.__file__)),protocol_hashes=s.protocol_hashes(),test_code_sha256=sha(Path(__file__)))
    (HERE/'SPATIAL_EXPLORATION_TEST_RESULT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

"""Isolated synthetic27-policy selection -> blind lock -> authorized statistics."""
import json, shutil, tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import evaluation_core as core
import select_development as sel
import analyze_confirmation as con

HERE=Path(__file__).resolve().parent

def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8')

def reference(storms,passes):
    counts=len(passes)*10;xy=np.tile(np.array([[16*j,0] for j in range(-5,5)]),(len(passes),1))
    qc=np.tile(np.arange(64)%4,(counts,1)).astype(np.int16);qc[:,60:]=-1
    native=np.arange(counts*64).reshape(counts,64);native[qc<0]=-1
    return dict(Yclasses=np.tile([.25]*4,(counts,1)),storm=np.repeat(storms,10),pass_id=np.repeat(passes,10),tie=np.array([f'{p}_{j}' for p in passes for j in range(10)]),xy=xy,query_classes=qc,native_id=native)

def main():
    with tempfile.TemporaryDirectory(dir=HERE,prefix='synthetic_pipeline_') as temporary:
        base=Path(temporary);design=base/'design';ex=base/'execution';design.mkdir();sel.HERE=design;con.HERE=design
        try:
            for name in sel.CONTRACTS+con.CODE_FILES+['PMW_DIAGNOSTIC_SUPPLEMENT.json']:shutil.copy2(HERE/name,design/name)
            # Codes copied byte-for-byte; synthetic lock is isolated and never production authorization.
            put(design/'ANALYSIS_IMPLEMENTATION_LOCK.json',dict(status='TESTED_AND_FROZEN_BEFORE_CONFIRMATION_ACCESS',code_hashes={name:core.sha(design/name) for name in con.CODE_FILES},contract_hashes=sel.contract_hashes(),synthetic_fixture_only=True))
            bank=ex/'development_bank';bank.mkdir(parents=True)
            storms=[f'old{i%20:02d}' for i in range(35)];pids=[f'dev{i}' for i in range(35)];ref=reference(storms,pids)
            np.savez_compressed(bank/'REFERENCE.npz',**ref)
            rows={k:ref[k] for k in ['Yclasses','storm','pass_id','tie','xy']};np.savez_compressed(bank/'ROWS.npz',**rows)
            put(bank/'READY.json',dict(status='COMPLETE_PREVIOUS20_EXPOSED_DEVELOPMENT_BANK',storms=20,files={name:dict(sha256=core.sha(bank/name)) for name in ['REFERENCE.npz','ROWS.npz']}))
            factors=dict(B0=1,C=.9,D=.8,I=.7,E=.6)
            for m,e in sel.POLICIES:
                for s in sel.SEEDS:
                    model=ex/'checkpoints'/f'B0_seed{s}_epoch160.pt' if m=='B0' else ex/'models'/m/f'seed{s}'/f'MODEL_epoch{e}.pt'
                    model.parent.mkdir(parents=True,exist_ok=True);model.write_text(f'SYNTHETIC_ONLY_{m}_{s}_{e}')
                    path=ex/'development_predictions'/m/f'seed{s}'/f'PRED_epoch{e}.npz';path.parent.mkdir(parents=True,exist_ok=True)
                    p=np.tile(np.array([.25]*4)+np.array([-.1,.1,0,0])*factors[m]*(.9 if e==40 else 1),(len(ref['tie']),1))
                    np.savez_compressed(path,tta_full=p,tta_observed=p,**{k:ref[k] for k in ['storm','pass_id','tie','xy']},class_order=[0,1,2,4])
                    put(path.with_suffix('.json'),dict(status='COMPLETE',config=m,seed=s,epoch=e,prediction_sha256=core.sha(path),bank_ready_sha256=core.sha(bank/'READY.json'),checkpoint_sha256=core.sha(model),new_confirmation_labels_read=False))
            chosen=sel.run(ex,design/'DEVELOPMENT_SELECTION.json')
            assert chosen['baseline']['config']=='I' and chosen['candidate']['config']=='E' and chosen['baseline']['epoch']==chosen['candidate']['epoch']==40
            assert sel.run(ex,design/'DEVELOPMENT_SELECTION.json')==chosen
            # Three entirely separate synthetic confirmation storms.
            pids=[f'newpass{i}' for i in range(3)];storms=[f'newstorm{i}' for i in range(3)];fresh=reference(storms,pids)
            source=ex/'source';source.mkdir();put(source/'FINAL_MANIFEST.json',dict(data_state='COMPLETE',rows=[dict(pass_id=p,storm=s) for p,s in zip(pids,storms)]))
            put(source/'PLAN.json',dict(target_ready_storms=40,maximum_full_DPR_admissions=44,candidates=[dict(ATCF_ID=s) for s in storms],excluded_storms=sorted(set(ref['storm']))))
            inputs=ex/'confirmation_inputs';inputs.mkdir();records=[]
            for p,s in zip(pids,storms):
                path=inputs/(p+'.npz');np.savez_compressed(path,X=np.zeros((1,1)),pass_id=p,storm=s);records.append(dict(file=str(path),pass_id=p,storm=s,sha256=core.sha(path)))
            put(inputs/'READY.json',dict(status='COMPLETE_IR_ONLY_NO_NEW_REFERENCE_READ',target_labels_or_masks_read=False,source_manifest_sha256=core.sha(source/'FINAL_MANIFEST.json'),records=records))
            for job in chosen['required_confirmation_predictions']:
                m,s,e=job['config'],job['seed'],job['epoch'];path=ex/'confirmation_predictions'/m/f'seed{s}'/f'PRED_epoch{e}.npz';path.parent.mkdir(parents=True,exist_ok=True)
                vector=np.array([.25]*4)+np.array([-.1,.1,0,0])*factors[m]
                fine=np.broadcast_to(vector[None,:,None,None],(3,4,260,260)).astype(np.float32).copy();full=fine.reshape(3,4,65,4,65,4).mean((3,5))
                np.savez_compressed(path,fine_prob=fine,full_prob=full,storm=storms,pass_id=pids,class_order=[0,1,2,4])
                model=ex/'checkpoints'/f'B0_seed{s}_epoch160.pt' if m=='B0' else ex/'models'/m/f'seed{s}'/f'MODEL_epoch{e}.pt'
                put(path.with_suffix('.json'),dict(status='COMPLETE_BLIND_IR_ONLY_PREDICTION',config=m,seed=s,epoch=e,prediction_sha256=core.sha(path),input_ready_sha256=core.sha(inputs/'READY.json'),checkpoint_sha256=core.sha(model),D4_transforms=8,predictor_sha256='synthetic_only',new_reference_or_support_read=False))
            predlock=con.freeze_predictions(ex,design/'CONFIRMATION_PREDICTIONS_LOCK.json')
            assert con.freeze_predictions(ex,design/'CONFIRMATION_PREDICTIONS_LOCK.json')==predlock
            refpath=base/'SYNTHETIC_REFERENCE.npz';np.savez_compressed(refpath,**fresh)
            receipt=dict(synthetic_fixture_only=True,analysis_authorized=True,authorized_by_controller='01a1ced0-2b64-7093-af9e-fa992e6682ba',model_selection_label_exposure_before_prediction_lock=False,acquisition_QC_label_access=True,reference_sha256=core.sha(refpath),predictions_lock_sha256=core.sha(design/'CONFIRMATION_PREDICTIONS_LOCK.json'))
            for key in ['selection_sha256','analysis_implementation_lock_sha256','input_ready_sha256','source_manifest_sha256','source_plan_sha256']:receipt[key]=predlock[key]
            put(base/'SYNTHETIC_RECEIPT.json',receipt)
            result=con.run(ex,refpath,base/'SYNTHETIC_RECEIPT.json',design/'SYNTHETIC_RESULT.json')
            assert result['new_storms']==3 and result['primary_comparator']=='I' and result['final_model_choice']['candidate_adopted']
            assert con.run(ex,refpath,base/'SYNTHETIC_RECEIPT.json',design/'SYNTHETIC_RESULT.json')==result
            # Optional PMW comparator: only two of three passes valid, same support for IR.
            diag=ex/'teacher_confirmation_diagnostic';diag.mkdir();prob=np.broadcast_to(np.array([.25]*4)[None,:,None,None],(3,4,65,65)).copy();valid=np.ones((3,65,65),bool);valid[0]=False
            path=diag/'PREDICTIONS.npz';np.savez_compressed(path,probability=prob,feature_valid=valid,pass_id=pids,storm=storms,class_order=[0,1,2,4]);put(diag/'READY.json',{});put(diag/'PLAN.json',{})
            entry=dict(status='FROZEN_BLIND_PMW_DIAGNOSTIC',file=str(path),prediction_sha256=core.sha(path),ready_sha256=core.sha(diag/'READY.json'),plan_sha256=core.sha(diag/'PLAN.json'),protocol_sha256=core.sha(design/'PMW_DIAGNOSTIC_SUPPLEMENT.json'))
            cache={(r['config'],r['seed'],r['epoch']):con.extract_entry(r,fresh) for r in predlock['predictions']}
            diagnostic=con.pmw_diagnostic(fresh,cache,chosen,entry)
            assert diagnostic['retained_passes']==2 and diagnostic['retained_cells']==20 and diagnostic['PMW']['metrics']['macro']['cell_MSE']==0
            assert diagnostic['candidate']['metrics']['n_cells']==20 and result['new_cells']==30
            # Mutating one frozen prediction must invalidate the frozen prediction boundary.
            with Path(predlock['predictions'][0]['file']).open('ab') as f:f.write(b'changed')
            try:con.freeze_predictions(ex,design/'CONFIRMATION_PREDICTIONS_LOCK.json');raise AssertionError('Changed prediction accepted')
            except ValueError:pass
        finally:
            sel.HERE=HERE;con.HERE=HERE
    result=dict(status='PASS',UTC=datetime.now(timezone.utc).isoformat(),checks=['Complete synthetic27-prediction selection and exact rerun','15 required blind jobs and immutable lock','Hash-authorized three-storm confirmation through full file interface','PMW common-support pass exclusion does not change primary support','Tampered prediction rejected'],new_confirmation_labels_read=False,all_confirmation_fixtures_synthetic=True,test_code_sha256=core.sha(Path(__file__)),analysis_code_hashes={name:core.sha(HERE/name) for name in con.CODE_FILES})
    (HERE/'PIPELINE_TEST_RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()

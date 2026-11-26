"""Controller's reference-free audit of actual prediction bytes before unsealing."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys
sys.dont_write_bytecode=True
import numpy as np
HERE=Path(__file__).resolve().parent;EX=HERE/'execution';DES=HERE/'design'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
    if sha(p)!=h:raise ValueError('Hash mismatch '+str(p))

def inspect_prediction(path,pids,storms,entry,code_hashes):
    check(path,entry['prediction_sha256']);check(path.with_suffix('.json'),entry['sidecar_sha256'])
    receipt=read(path.with_suffix('.json'));assert receipt['new_reference_or_support_read'] is False
    assert receipt['predictor_sha256'] in code_hashes,'Predictor source bytes not retained'
    with np.load(path) as z:
        np.testing.assert_array_equal(z['pass_id'],pids);np.testing.assert_array_equal(z['storm'],storms);np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
        fine=z['fine_prob'];full=z['full_prob']
    assert fine.shape==(len(pids),4,260,260) and full.shape==(len(pids),4,65,65)
    assert np.isfinite(fine).all() and np.isfinite(full).all()
    assert fine.min()>=-1e-7 and fine.max()<=1+1e-7
    error=float(np.max(np.abs(fine.sum(1,dtype=float)-1)))
    assert error<=2e-5
    pooling=float(np.max(np.abs(fine.reshape(len(pids),4,65,4,65,4).mean((3,5),dtype=float)-full)))
    assert pooling<=2e-6
    m,s,e=entry['config'],entry['seed'],entry['epoch']
    checkpoint=EX/'checkpoints'/f'B0_seed{s}_epoch160.pt' if m=='B0' else EX/'models'/m/f'seed{s}'/f'MODEL_epoch{e}.pt'
    check(checkpoint,entry['checkpoint_sha256'])
    return dict(config=m,seed=s,epoch=e,prediction_sha256=entry['prediction_sha256'],checkpoint_sha256=entry['checkpoint_sha256'],max_probability_sum_error=error,max_fullcell_pooling_error=pooling,probability_min=float(fine.min()),probability_max=float(fine.max()),passes=len(pids))

def main():
    assert not (EX/'confirmation_reference/REFERENCE.npz').exists(),'This audit must precede reference extraction'
    core=read(DES/'CONFIRMATION_PREDICTIONS_LOCK.json');assert core['status']=='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS'
    bindings={'selection_sha256':DES/'DEVELOPMENT_SELECTION.json','analysis_implementation_lock_sha256':DES/'ANALYSIS_IMPLEMENTATION_LOCK.json','input_ready_sha256':EX/'confirmation_inputs/READY.json','source_manifest_sha256':EX/'source/FINAL_MANIFEST.json','source_plan_sha256':EX/'source/PLAN.json'}
    for key,path in bindings.items():check(path,core[key])
    inputs=read(EX/'confirmation_inputs/READY.json');assert inputs['target_labels_or_masks_read'] is False
    records=inputs['records'];pids=np.array([r['pass_id'] for r in records]);storms=np.array([r['storm'] for r in records])
    for rec in records:check(EX/'confirmation_inputs'/Path(rec['file']).name,rec['sha256'])
    code_hashes={sha(p) for p in EX.glob('*.py')};reports=[]
    for entry in core['predictions']:
        path=EX/'confirmation_predictions'/entry['config']/f'seed{entry["seed"]}'/f'PRED_epoch{entry["epoch"]}.npz'
        reports.append(inspect_prediction(path,pids,storms,entry,code_hashes))
    pmw=core['PMW_diagnostic'];pmw_report=dict(status=pmw['status'])
    if pmw['status']=='FROZEN_BLIND_PMW_DIAGNOSTIC':
        path=EX/'teacher_confirmation_diagnostic/PREDICTIONS.npz';check(path,pmw['prediction_sha256'])
        with np.load(path) as z:
            q=z['probability'];v=z['feature_valid'];np.testing.assert_array_equal(z['pass_id'],pids);np.testing.assert_array_equal(z['storm'],storms)
        assert q.shape==(len(pids),4,65,65) and v.shape==(len(pids),65,65)
        assert np.isfinite(q).all() and q.min()>=0 and q.max()<=1 and np.max(np.abs(q.sum(1)-1))<2e-6
        pmw_report.update(prediction_sha256=sha(path),valid_cells=int(v.sum()))
    companion_path=DES/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json'
    if (DES/'SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json').exists():
        assert companion_path.exists(),'Wait for terminal exploration decision and companion lock'
        companion=read(companion_path)
        check(DES/'CONFIRMATION_PREDICTIONS_LOCK.json',companion['core_predictions_lock_sha256'])
        check(DES/'DEVELOPMENT_SELECTION.json',companion['selection_sha256'])
        check(DES/'SPATIAL_EXPLORATION_DECISION.json',companion['decision_sha256'])
        check(DES/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json',companion['implementation_lock_sha256'])
        assert companion['new_confirmation_labels_read'] is False
        decision=read(DES/'SPATIAL_EXPLORATION_DECISION.json')
        assert companion['trigger_J']==decision['trigger_J']
        j_reports=[]
        if companion['trigger_J']:
            assert companion['status']=='ALL_REQUIRED_J_PREDICTIONS_FROZEN'
            assert len(companion['predictions'])==3
            assert {e['seed'] for e in companion['predictions']}=={2026111201,2026111211,2026111221}
            check(DES/'SPATIAL_EXPLORATION_DEVELOPMENT.json',companion['J_development_report_sha256'])
            for entry in companion['predictions']:
                assert entry['config']=='J' and entry['epoch']==40 and entry['new_reference_or_support_read'] is False
                assert entry['input_ready_sha256']==core['input_ready_sha256']
                path=EX/'confirmation_predictions/J'/f'seed{entry["seed"]}'/'PRED_epoch40.npz'
                j_reports.append(inspect_prediction(path,pids,storms,entry,code_hashes))
        else:
            assert companion['status']=='NOT_TRIGGERED_FROZEN' and not companion['predictions']
        companion_hash=sha(companion_path)
    else:companion_hash=None;j_reports=[]
    result=dict(status='PASS_INDEPENDENT_CONTROLLER_BLIND_PAYLOAD_AUDIT',UTC=datetime.now(timezone.utc).isoformat(),predictions_lock_sha256=sha(DES/'CONFIRMATION_PREDICTIONS_LOCK.json'),spatial_companion_lock_sha256=companion_hash,metadata_audit_sha256=sha(HERE/'ROOT_CONFIRMATION_METADATA_AUDIT.json'),input_ready_sha256=sha(EX/'confirmation_inputs/READY.json'),code_sha256=sha(Path(__file__)),core_predictions=reports,PMW_diagnostic=pmw_report,source_categories_or_support_arrays_read=False,new_reference_not_yet_extracted=True)
    result['exploratory_J_predictions']=j_reports
    output=HERE/'ROOT_BLIND_PREDICTION_AUDIT.json';assert not output.exists(),'Preserve original pre-unseal audit'
    output.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in result.items() if k not in ['core_predictions']},indent=2))

if __name__=='__main__':main()

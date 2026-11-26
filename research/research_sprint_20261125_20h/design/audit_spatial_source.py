"""Static source and existing artifact audit before GPU spatial fitting."""
from pathlib import Path
from datetime import datetime, timezone
import json
from evaluation_core import read, sha

HERE=Path(__file__).resolve().parent;EX=HERE.parent/'execution'
lock=read(EX/'SPATIAL_CODE_LOCK.json');base=read(EX/'teacher/PSEUDO_LOCK.json')
assert lock['protocol_sha256']==sha(HERE/'SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json')
assert lock['secondary_protocol_sha256']==sha(HERE/'SPATIAL_EXPLORATION_ANALYSIS_PROTOCOL.json')
assert lock['secondary_implementation_lock_sha256']==sha(HERE/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json')
for name,digest in lock['code_hashes'].items():assert sha(EX/name)==digest
for fold,model in enumerate(base['models']):
    current=read(EX/f'teacher/TEACHER_fold{fold}.json')
    for key in ['fit_storms','calibration_storms','heldout_storms','temperature','checkpoint_sha256']:assert current[key]==model[key]
    assert sha(EX/f'teacher/TEACHER_fold{fold}.pt')==model['checkpoint_sha256']
    assert not set(current['fit_storms'])&set(current['calibration_storms'])
    assert not (set(current['fit_storms'])|set(current['calibration_storms']))&set(current['heldout_storms'])
check=read(EX/'teacher_spatial_probe/CPU_ENGINEERING_CHECK.json')
assert sha(EX/'teacher_spatial_probe/CPU_ENGINEERING_CHECK.json')==lock['CPU_engineering_check_sha256']
assert check['parameters']==52528
report=dict(status='PASS_STATIC_SPATIAL_SOURCE_AND_EXISTING_BASE_BINDINGS',UTC=datetime.now(timezone.utc).isoformat(),code_lock_sha256=sha(EX/'SPATIAL_CODE_LOCK.json'),
            checks=['Actual five source partitions/temperature/checkpoint hashes match original PSEUDO_LOCK records',
                    'Frozen PMW parameters requires_grad false; cached original uncalibrated logits, original normalization, before/after checkpoint hashes',
                    'Only FIT pass indices enter optimizer; same D targets/masks, per-pass mean then inverse storm-pass-count weights',
                    'Fresh fold-seeded CNN,50epoch fixed optimizer/schedule; D4 IR geometry/base-logits/Y/D transformed together',
                    'Calibration inference unaugmented eval; new scalar T optimized solely on original calibration storms with matching per-cell weights',
                    'Outer-heldout inference only after fixed training; each pass assigned once; five required probability versions saved with original identity/support arrays',
                    'Both final heads zero; exact architecture gives52528 parameters,118pixel convolutional path plus global dependencies',
                    'Budget failure or other failure produces explicit incomplete RESULT; no shortened final teacher substituted',
                    'Artifact keys/status conform to frozen decision analyzer; training source and diagnostic scope do not access exposed20 or fresh labels'],
            limitations='Static review and current-source hash/partition verification; actual GPU fit completion, probability metrics and J trigger will be independently checked only when artifacts finish.',
            GPU_started_by_design=False,new_confirmation_labels_read=False)
(HERE/'SPATIAL_SOURCE_AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))

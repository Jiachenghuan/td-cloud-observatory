"""Independent audit of the single CPU-only joint teacher exploratory probe."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
from evaluation_core import read, sha, evaluate, canonical_probability

HERE=Path(__file__).resolve().parent;EX=HERE.parent/'execution';PROBE=EX/'teacher_joint_probe'

def main():
    result=read(PROBE/'RESULT.json');protocol=read(PROBE/'PROBE_PROTOCOL.json');original=read(EX/'teacher/PSEUDO_LOCK.json')
    assert result['protocol_sha256']==sha(PROBE/'PROBE_PROTOCOL.json')
    assert result['probability_sha256']==sha(PROBE/'PSEUDO.npz') and result['IR_summaries_sha256']==sha(PROBE/'IR_SUMMARIES.npz')
    assert protocol['code_sha256']==sha(EX/'probe_joint_teacher.py') and protocol['helper_sha256']==sha(EX/'fit_teacher_v2.py')
    assert protocol['prior_teacher_lock_sha256']==sha(EX/'teacher/PSEUDO_LOCK.json')
    assert protocol['feature_sha256']==sha(EX/'teacher/FEATURES.npz')
    assert result['student_trained'] is False and result['development_or_new_confirmation_labels_read'] is False and result['primary_experiment_changed'] is False
    for part,old in zip(result['partitions'],original['models']):
        for k in ['fold','fit_storms','calibration_storms','heldout_storms']:assert part[k]==old[k]
        assert not set(part['fit_storms'])&set(part['calibration_storms'])
        assert not (set(part['fit_storms'])|set(part['calibration_storms']))&set(part['heldout_storms'])
        assert sha(PROBE/f'TEACHER_fold{part["fold"]}.pt')==part['checkpoint_sha256']
    with np.load(PROBE/'PSEUDO.npz') as z:j={k:z[k].copy() for k in z.files}
    with np.load(EX/'teacher/PSEUDO.npz') as z:p={k:z[k].copy() for k in z.files}
    for k in ['D','extension','feature_valid','teacher_target','pass_id','storm','class_order']:np.testing.assert_array_equal(j[k],p[k])
    mask=p['D'];scene,yy,xx=np.nonzero(mask);target=canonical_probability(np.moveaxis(p['teacher_target'],1,-1)[mask])
    d=dict(Yclasses=target,storm=p['storm'][scene],pass_id=p['pass_id'][scene],tie=np.array([f'{p["pass_id"][i]}:{y*65+x}' for i,y,x in zip(scene,yy,xx)]),xy=np.stack([(xx-32)*16,(yy-32)*16],axis=1))
    metrics={name:evaluate(d,np.moveaxis(a['prob'],1,-1)[mask],perpass=True) for name,a in [('PMW28',p),('Joint55',j)]}
    delta={key:metrics['Joint55']['macro'][key]-metrics['PMW28']['macro'][key] for key in ['radial_G','cell_MSE','soft_CE']}
    assert all(v>0 for v in delta.values())
    for name,key in [('PMW28','PMW_only'),('Joint55','joint_PMW_IR_summaries')]:
        for source,destination in [('G','radial_G'),('MSE','cell_MSE'),('soft_CE','soft_CE')]:
            assert abs(result[key][source]-metrics[name]['macro'][destination])<2e-6
    out=dict(status='PASS_SINGLE_CPU_PROBE_AUDIT_NO_STUDENT_BRANCH',UTC=datetime.now(timezone.utc).isoformat(),
             result_sha256=sha(PROBE/'RESULT.json'),protocol_sha256=sha(PROBE/'PROBE_PROTOCOL.json'),partitions_exactly_match_formal_teacher=True,
             D_extension_targets_and_identities_bitwise_unchanged=True,fit_only_preprocessing_reviewed=True,
             feature_caveat='Direct deterministic27 IR summaries; three valid-fraction standard deviations floor0.1 was predeclared; not full-IR conditioning.',
             metrics=metrics,Joint55_minus_PMW28=delta,
             interpretation='This single fixed55-dimensional teacher configuration did not improve training-domain storm-heldout G, MSE or CE. No evidence here to justify launching J; this is not proof that all joint teachers or IR information are useless, nor a test of transfer performance.',
             decision='Preserve negative probe; no J student, no primary E/Bstar/policy or mechanism-family change. Any future authorized exploration must be separately frozen before fresh outcomes.',
             formal_selection_independence='Probe uses only original107 teacher-training cohort. Original20 development and new confirmation were not used. Probe is not a candidate or an input to the deterministic27-prediction core selection rule.',
             new_confirmation_labels_read=False)
    (HERE/'JOINT_PROBE_AUDIT.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:v for k,v in out.items() if k!='metrics'},indent=2))

if __name__=='__main__':main()

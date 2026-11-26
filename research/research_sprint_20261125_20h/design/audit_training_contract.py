"""Read-only independent CPU audit of training artifacts; never opens fresh data."""
import hashlib, json, math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
EX = HERE.parent / 'execution'
OLD = ROOT / 'research/final_round_20261112/execution'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def main():
    lock = read(EX / 'teacher/FEATURE_LOCK.json')
    audit = read(EX / 'teacher/FEATURE_AUDIT.json')
    assert sha(EX / 'teacher/FEATURES.npz') == lock['feature_sha256']
    assert sha(EX / 'teacher/FEATURE_AUDIT.json') == lock['audit_sha256']
    assert sha(EX / 'build_teacher_features.py') == lock['builder_sha256']
    assert sha(HERE / 'CORE_SUPPLEMENT_V2.json') == lock['supplement_sha256']
    with np.load(EX / 'teacher/FEATURES.npz') as z:
        a = {k: z[k].copy() for k in z.files}
    records = read(OLD / 'bank_local/READY.json')['records']
    assert a['pass_id'].tolist() == [r['pass_id'] for r in records]
    assert a['storm'].tolist() == [r['storm'] for r in records]
    assert a['class_order'].tolist() == [0, 1, 2, 4]
    d, e, v = [a[k] for k in ['D', 'extension', 'feature_valid']]
    original = np.load(OLD / 'bank_local/M.npy', mmap_mode='r') > 0
    y = np.load(OLD / 'bank_local/Y.npy', mmap_mode='r')
    assert not (d & e).any() and not ((d | e) & ~v).any()
    assert not (d & ~original).any()
    assert np.isfinite(a['features'][v]).all()
    target = a['teacher_target'].transpose(0, 2, 3, 1)
    assert np.isfinite(target[d]).all() and (target[d] >= 0).all()
    assert np.allclose(target[d].sum(-1), 1, atol=1e-6)
    assert (d.sum((1, 2)) >= 10).all() and (e.sum((1, 2)) >= 10).all()
    delta = np.abs(target - y.transpose(0, 2, 3, 1))[d]
    folds = read(OLD / 'FOLDS.json')['storm_to_fold']
    storms = set(a['storm'].tolist())
    partitions = []
    for fold in range(5):
        held = sorted(s for s in storms if folds[s] == fold)
        outer = sorted(storms - set(held), key=lambda s: hashlib.sha256(f'2026112501|outer{fold}|{s}'.encode()).hexdigest())
        cal = outer[:math.ceil(.2 * len(outer))]
        fit = outer[len(cal):]
        assert not (set(fit) & set(cal) or set(held) & (set(fit) | set(cal)))
        assert set(fit) | set(cal) | set(held) == storms
        record_path = EX / f'teacher/TEACHER_fold{fold}.json'
        actual = read(record_path) if record_path.exists() else None
        if actual:
            assert actual['fit_storms'] == fit and actual['calibration_storms'] == cal and actual['heldout_storms'] == held
            assert .5 <= actual['temperature'] <= 5
        partitions.append(dict(fold=fold, fit_storms=fit, calibration_storms=cal, heldout_storms=held, fitted_record_verified=actual is not None))
    student = read(EX / 'STUDENT_LOCK_v2.json')
    assert sha(EX / 'train_student_v2.py') == student['trainer_sha256']
    assert student['lr_start'] == 3e-5 and student['lr_end'] == 3e-6
    assert student['epochs'] == 40 and student['configs'] == ['C', 'D', 'E', 'I']
    irpath = EX / 'teacher_ir/OOF_PROB.npz'
    assert sha(irpath) == student['IR_teacher_probability_sha256']
    with np.load(irpath) as z:
        ir = z['prob']
        assert ir.shape == (177, 4, 65, 65)
        assert np.isfinite(ir).all() and (ir >= 0).all()
        assert np.allclose(ir.sum(1), 1, atol=1e-5)
    result = dict(status='PASS_TRAINING_INPUT_AND_SOURCE_AUDIT', UTC=datetime.now(timezone.utc).isoformat(), feature_sha256=lock['feature_sha256'], student_trainer_sha256=student['trainer_sha256'], training_passes=len(records), training_storms=len(storms), original_cells=int(original.sum()), D_cells=int(d.sum()), extension_cells=int(e.sum()), excluded_original_cells=int((original & ~d).sum()), fallback_passes=0, teacher_target_original_Y_mean_abs=float(delta.mean()), teacher_target_original_Y_max_abs=float(delta.max()), teacher_target_original_Y_different_cells=int((delta.max(-1)>1e-7).sum()), partitions=partitions, source_review=['fit-only weighted normalization; storm/pass/cell weights', 'calibration storms separate from fit and outer-heldout', 'outer-heldout predictions only', 'paired student RNG and fresh optimizer; D4 transforms labels and KD masks jointly', 'D .5 mean_D; E/I .25 mean_D + .25 mean_extension: equal per-pass mass', 'I replaces probabilities only; uses exact PMW support masks'], limits=['Fitted teacher records are only verified when present; rerun after PSEUDO_LOCK.', 'Input probabilities and source reviewed; no claim of validated off-swath truth.'], fresh_confirmation_accessed=False)
    (HERE / 'TRAINING_CONTRACT_AUDIT.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['partitions', 'source_review']}, indent=2))

if __name__ == '__main__':
    main()

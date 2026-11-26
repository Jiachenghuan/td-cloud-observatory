"""Recover a storm-cross-fitted IR self-teacher from immutable prior predictions.

This reuses completed B0 validation predictions, never full-fit predictions.
It performs no optimization and reads no current confirmation observations.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'research/final_round_20261112/execution'
SEEDS = [2026111201, 2026111211, 2026111221]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior-models', type=Path, default=Path('F:/CodexScratch/random_signal_final_round_20261112/models'))
    args = parser.parse_args()
    output = HERE / 'teacher_ir'
    output.mkdir(exist_ok=True)
    if (output / 'IR_TEACHER_LOCK.json').exists():
        lock = read(output / 'IR_TEACHER_LOCK.json')
        assert sha(output / 'OOF_PROB.npz') == lock['probability_sha256']
        print('ALREADY_COMPLETE_AND_VERIFIED')
        return
    started = time.perf_counter()
    bank_ready_path = OLD / 'bank_local/READY.json'
    records = read(bank_ready_path)['records']
    folds = read(OLD / 'FOLDS.json')['storm_to_fold']
    assert len(records) == 177 and len(folds) == 107
    prediction = np.zeros((len(records), 4, 65, 65), dtype=np.float32)
    coverage = np.zeros((len(SEEDS), len(records)), dtype=np.int32)
    evidence = []
    for seed_index, seed in enumerate(SEEDS):
        for fold in range(5):
            folder = args.prior_models / 'B0' / f'seed{seed}' / f'fold{fold}'
            plan = read(folder / 'PLAN.json')
            result = read(folder / 'RESULT.json')
            assert plan['config'] == 'B0' and plan['seed'] == seed and plan['fold'] == fold
            assert result['status'] == 'COMPLETE_FOLD'
            train = np.asarray(plan['train_passes'], dtype=np.int32)
            validation = np.asarray(plan['validation_passes'], dtype=np.int32)
            assert set(train).isdisjoint(validation) and set(train) | set(validation) == set(range(len(records)))
            train_storms = {records[index]['storm'] for index in train}
            target_storms = {records[index]['storm'] for index in validation}
            assert train_storms.isdisjoint(target_storms)
            assert all(folds[storm] == fold for storm in target_storms)
            probability_path = folder / 'FINE_epoch160_tta.npz'
            digest = sha(probability_path)
            assert digest == result['files'][probability_path.name]['sha256']
            with np.load(probability_path, allow_pickle=False) as archive:
                scene_index = archive['scene_index'].copy()
                fine = archive['fine_prob'].copy()
            np.testing.assert_array_equal(scene_index, validation)
            assert fine.shape == (len(validation), 4, 260, 260)
            assert np.isfinite(fine).all() and fine.min() >= 0 and fine.max() <= 1
            coarse = fine.reshape(len(validation), 4, 65, 4, 65, 4).mean(axis=(3, 5))
            np.testing.assert_allclose(coarse.sum(1), 1, atol=3e-6, rtol=0)
            prediction[validation] += coarse / len(SEEDS)
            coverage[seed_index, validation] += 1
            evidence.append(dict(
                seed=seed, fold=fold, file=str(probability_path), sha256=digest,
                result_sha256=sha(folder / 'RESULT.json'), plan_sha256=sha(folder / 'PLAN.json'),
                train_passes=train.tolist(), target_passes=validation.tolist(),
                fit_storms=sorted(train_storms), heldout_storms=sorted(target_storms),
                target_storm_seen_in_fit=False,
            ))
        print('IR_TEACHER_SEED_COMPLETE', seed, flush=True)
    np.testing.assert_array_equal(coverage, np.ones_like(coverage))
    np.testing.assert_allclose(prediction.sum(1), 1, atol=3e-6, rtol=0)
    np.savez_compressed(output / 'OOF_PROB.npz', prob=prediction,
                        pass_id=np.array([record['pass_id'] for record in records]),
                        storm=np.array([record['storm'] for record in records]),
                        class_order=np.array([0, 1, 2, 4]))
    lock = dict(
        status='READY_CROSSFITTED_IR_TEACHER_PROBABILITIES', UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        probability_sha256=sha(output / 'OOF_PROB.npz'), builder_sha256=sha(Path(__file__)),
        bank_ready_sha256=sha(bank_ready_path), folds_sha256=sha(OLD / 'FOLDS.json'),
        passes=177, storms=107, seeds=SEEDS, epoch=160, tta='D4 probability average',
        source='Original B0 storm-held-out fold predictions; never the full-107-fit predictions',
        aggregation='Fine probabilities averaged to16km, then equally across the three seeds',
        temperature=1, calibration_fitted=False, further_teacher_training=False,
        purpose='Strong IR-only self-distillation control for the PMW supervision package; teacher architecture and calibration are not matched',
        KD_masks='Use exactly the final frozen PMW D and extension masks; this probability archive itself defines no reference support',
        new_confirmation_labels_read=False, seconds=time.perf_counter() - started, sources=evidence)
    (output / 'IR_TEACHER_LOCK.json').write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: lock[key] for key in ['status', 'probability_sha256', 'passes', 'storms', 'seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""One training-only probe: add directly observed IR summaries to the PMW teacher.

No student is trained here. This does not change the locked primary experiment.
The extra IR features are deterministic measurements, not learned predictions,
so they cannot carry other-fold labels into the teacher's held-out storms.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from fit_teacher_v2 import weighted_rows

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'teacher_joint_probe'
OLD = ROOT / 'research/final_round_20261112/execution'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def evaluate(probability, target, mask, storms):
    axis = np.arange(-32, 33) * 16
    xx, yy = np.meshgrid(axis, axis); radius = np.hypot(xx, yy)
    rows = []
    for index in range(len(storms)):
        p, y, m = probability[index].astype(float), target[index].astype(float), mask[index]
        mse = ((p - y) ** 2).mean(0)[m].mean()
        ce = -(y[:, m] * np.log(np.maximum(p[:, m], 1e-12))).sum(0).mean()
        rings = []
        for ring in range(5):
            selected = m & (radius >= ring * 100) & ((radius < (ring + 1) * 100) if ring < 4 else (radius <= 500))
            if selected.sum() >= 10:
                rings.append(abs(p[1:3][:, selected].mean(1) - y[1:3][:, selected].mean(1)).mean())
        rows.append([np.mean(rings), mse, ce])
    rows = np.asarray(rows)
    by_storm = np.stack([rows[storms == storm].mean(0) for storm in np.unique(storms)])
    return dict(G=float(by_storm[:, 0].mean()), MSE=float(by_storm[:, 1].mean()), soft_CE=float(by_storm[:, 2].mean()))


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT / 'PROBE_PROTOCOL.json').exists(), 'One fixed probe only; do not overwrite or retune'
    teacher_lock = HERE / 'teacher/PSEUDO_LOCK.json'
    original = json.loads(teacher_lock.read_text(encoding='utf-8'))
    feature_path = HERE / 'teacher/FEATURES.npz'
    protocol = dict(
        status='FROZEN_BEFORE_TRAINING_ONLY_JOINT_TEACHER_PROBE', UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        purpose='Assess conditional input alignment as a scientifically motivated option for the one reserved exploration slot',
        hypothesis='PMW-only posterior transfer need not preserve IR-conditional information; direct IR summaries may improve the teacher configuration',
        scope='Training107 only, same five fixed fit/calibration/heldout partitions and same target/support; no development or new confirmation labels',
        extra_features='For each ofthree times, four radiometric project channels have valid-query mean/std plus one four-band valid fraction;27features',
        input_dimension=55, architecture='55-64ReLU-64ReLU-4', epochs=200, batch=4096, lr=.001, weight_decay=.0001,
        seed=2026112501, calibration='Same independent calibration storms, one bounded temperature[.5,5]',
        preprocessing='Fit-storm weighted mean/std only. Three valid-fraction columns have standard-deviation floor0.1 to avoid pathological normalization of constant masks; other columns floor1e-6.',
        no_learned_IR_features=True, no_new_GPU_fits=True, fixed_primary_E_unchanged=True,
        decision='Report all probe outcomes. No student or candidate change is automatic; any use of the single reserved three-student exploration slot needs a dated decision before fresh outcomes.',
        prior_teacher_lock_sha256=sha(teacher_lock), feature_sha256=sha(feature_path),
        bank_X_sha256=sha(OLD / 'bank_local/X.npy'), helper_sha256=sha(HERE / 'fit_teacher_v2.py'), code_sha256=sha(Path(__file__)))
    save(OUT / 'PROBE_PROTOCOL.json', protocol)
    started = time.perf_counter()
    with np.load(feature_path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    n = len(data['storm']); storms = data['storm']; mask = data['D']
    base = data['features'].reshape(n, 4225, 28)
    ir = np.zeros((n, 4225, 27), dtype=np.float32)
    bank = np.load(OLD / 'bank_local/X.npy', mmap_mode='r')
    for index in range(n):
        cells = np.asarray(bank[index, :, :520, :520], dtype=np.float32).reshape(22, 65, 8, 65, 8).transpose(0, 1, 3, 2, 4).reshape(22, 4225, 64)
        columns = []
        for time_index in range(3):
            valid = cells[15 + time_index] > .5
            count = valid.sum(1)
            spectral = cells[[4 * time_index, 4 * time_index + 1, 4 * time_index + 2, 12 + time_index]]
            mean = (spectral * valid[None]).sum(2) / count.clip(1)[None]
            variance = (((spectral - mean[:, :, None]) ** 2) * valid[None]).sum(2) / count.clip(1)[None]
            columns.extend([mean.T, np.sqrt(variance).T, (count / 64)[:, None]])
        ir[index] = np.concatenate(columns, axis=1)
    features = np.concatenate([base, ir], axis=2)
    assert features.shape == (177, 4225, 55) and np.isfinite(features).all()
    np.savez_compressed(OUT / 'IR_SUMMARIES.npz', features=ir, pass_id=data['pass_id'])
    targets = data['teacher_target'].transpose(0, 2, 3, 1).reshape(n, 4225, 4)
    probabilities = np.full_like(data['teacher_target'], .25)
    partitions = []
    for fold, partition in enumerate(original['models']):
        fit, calibration, heldout = [partition[key] for key in ['fit_storms', 'calibration_storms', 'heldout_storms']]
        assert not set(fit) & set(calibration) and not set(heldout) & (set(fit) | set(calibration))
        fi, fc, fw = weighted_rows(np.flatnonzero(np.isin(storms, fit)), mask, storms)
        ci, cc, cw = weighted_rows(np.flatnonzero(np.isin(storms, calibration)), mask, storms)
        xx = features[fi, fc].astype(np.float64)
        mean = np.average(xx, axis=0, weights=fw)
        std = np.sqrt(np.average((xx - mean) ** 2, axis=0, weights=fw)).clip(1e-6)
        std[[36, 45, 54]] = np.maximum(std[[36, 45, 54]], .1)
        tx = torch.from_numpy(((xx - mean) / std).astype(np.float32))
        ty, tw = torch.from_numpy(targets[fi, fc]), torch.from_numpy(fw * len(fw))
        cx = torch.from_numpy(((features[ci, cc] - mean) / std).astype(np.float32))
        cy, cweight = torch.from_numpy(targets[ci, cc]), torch.from_numpy(cw)
        torch.manual_seed(2026112501 + fold); rng = np.random.default_rng(2026112501 + fold)
        model = torch.nn.Sequential(torch.nn.Linear(55, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        fold_started = time.perf_counter()
        for epoch in range(200):
            order = rng.permutation(len(tx))
            for start in range(0, len(tx), 4096):
                ids = order[start:start + 4096]
                optimizer.zero_grad(set_to_none=True)
                loss = (-(ty[ids] * model(tx[ids]).log_softmax(1)).sum(1) * tw[ids]).mean()
                assert torch.isfinite(loss)
                loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            calibration_logits = model(cx)
        def calibration_loss(temperature):
            return float((-(cy * (calibration_logits / float(temperature)).log_softmax(1)).sum(1) * cweight).sum())
        optimum = minimize_scalar(calibration_loss, bounds=(.5, 5), method='bounded', options={'xatol': 1e-5})
        assert optimum.success
        temperature = float(optimum.x)
        with torch.inference_mode():
            for index in np.flatnonzero(np.isin(storms, heldout)):
                tensor = torch.from_numpy(((features[index] - mean) / std).astype(np.float32))
                probability = (model(tensor) / temperature).softmax(1).numpy().T.reshape(4, 65, 65)
                probability[:, ~data['feature_valid'][index]] = .25
                probabilities[index] = probability
        checkpoint_path = OUT / f'TEACHER_fold{fold}.pt'
        torch.save(dict(model=model.state_dict(), mean=mean, std=std, temperature=temperature, fold=fold, input_dimension=55), checkpoint_path)
        partitions.append(dict(fold=fold, fit_storms=fit, calibration_storms=calibration, heldout_storms=heldout,
                               temperature=temperature, checkpoint_sha256=sha(checkpoint_path), seconds=time.perf_counter() - fold_started,
                               calibration_softCE_before=calibration_loss(1), calibration_softCE_after=calibration_loss(temperature)))
        print('JOINT_TEACHER_FOLD', fold, partitions[-1]['seconds'], flush=True)
    np.testing.assert_allclose(probabilities.sum(1), 1, atol=3e-6, rtol=0)
    path = OUT / 'PSEUDO.npz'
    np.savez_compressed(path, prob=probabilities, D=mask, extension=data['extension'], feature_valid=data['feature_valid'],
                        teacher_target=data['teacher_target'], pass_id=data['pass_id'], storm=storms, class_order=data['class_order'])
    with np.load(HERE / 'teacher/PSEUDO.npz', allow_pickle=False) as archive:
        original_probabilities = archive['prob'].copy()
    result = dict(status='COMPLETE_TRAINING_ONLY_JOINT_TEACHER_PROBE',
                  protocol_sha256=sha(OUT / 'PROBE_PROTOCOL.json'), probability_sha256=sha(path),
                  IR_summaries_sha256=sha(OUT / 'IR_SUMMARIES.npz'), partitions=partitions,
                  PMW_only=evaluate(original_probabilities, data['teacher_target'], mask, storms),
                  joint_PMW_IR_summaries=evaluate(probabilities, data['teacher_target'], mask, storms),
                  seconds=time.perf_counter() - started, student_trained=False,
                  development_or_new_confirmation_labels_read=False, primary_experiment_changed=False)
    save(OUT / 'RESULT.json', result)
    print(json.dumps({key: result[key] for key in ['status', 'PMW_only', 'joint_PMW_IR_summaries', 'seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

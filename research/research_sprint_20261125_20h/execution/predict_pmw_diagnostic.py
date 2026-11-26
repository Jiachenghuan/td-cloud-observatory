"""Frozen PMW teacher diagnostic, using a strict radiometric-input allowlist.

This is a descriptive, microwave-input comparator, not an IR deployment model,
an accuracy upper bound or a candidate for development selection. Fresh type
labels, radar fields and reference masks are never decoded by this program.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'research/problem_research_20261029/control/sprint5h_v1/optional_environment_probe_v1/deps'))
sys.path.insert(0, str(HERE / 'source'))
import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree
from c_grid import laea, queries, circle_cells, flatx, flaty

torch.set_num_threads(2)
META = {'overpass_storm_metadata/storm_latitude', 'overpass_storm_metadata/storm_longitude', 'overpass_metadata/time'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def decode_input(file, name, accessed):
    parts = name.split('/')
    permitted = name in META or (
        len(parts) == 3 and parts[0] == 'passive_microwave' and parts[1] in ('S1', 'S2')
        and (parts[2] in ('latitude', 'longitude', 'ScanTime') or parts[2].startswith('TB_')))
    assert permitted, f'Non-input dataset forbidden: {name}'
    dataset = file[name]
    accessed.add(name)
    raw = np.asarray(dataset[...]); values = raw.astype(float); valid = np.isfinite(values)
    for key in ['_FillValue', 'missing_value']:
        if key in dataset.attrs:
            valid &= raw != np.asarray(dataset.attrs[key]).ravel()[0]
    if 'valid_range' in dataset.attrs:
        low, high = np.asarray(dataset.attrs['valid_range']).ravel()[:2]
        valid &= (raw >= low) & (raw <= high)
    values = values * float(np.asarray(dataset.attrs.get('scale_factor', 1)).ravel()[0]) + float(np.asarray(dataset.attrs.get('add_offset', 0)).ravel()[0])
    values[~valid] = np.nan
    return values


def input_features(path):
    accessed = set()
    with h5py.File(path, 'r') as file:
        get = lambda name: decode_input(file, name, accessed)
        lat0 = get('overpass_storm_metadata/storm_latitude').item()
        lon0 = get('overpass_storm_metadata/storm_longitude').item()
        epoch = get('overpass_metadata/time').item()
        nominal = 600 * int((epoch + 300) // 600)
        values, distances, times, channels = [], [], [], []
        for group in ['S1', 'S2']:
            prefix = 'passive_microwave/' + group + '/'
            channel_names = sorted(name for name in file[prefix[:-1]] if name.startswith('TB_'))
            x, y = laea(get(prefix + 'latitude'), get(prefix + 'longitude'), lat0, lon0)
            valid = np.isfinite(x) & np.isfinite(y)
            indices = np.flatnonzero(valid)
            distance, nearest = cKDTree(np.stack([x[valid], y[valid]], -1)).query(queries)
            selected = indices[nearest]
            scan_time = np.broadcast_to(get(prefix + 'ScanTime')[:, None], x.shape).ravel()[selected]
            values.append(np.stack([get(prefix + channel).ravel()[selected] for channel in channel_names], -1))
            distances.append(distance); times.append(scan_time); channels.extend(channel_names)
    assert len(channels) == 13
    tb = np.concatenate(values, axis=1)
    good = (np.isfinite(tb).all(1) & (distances[0] <= 8) & (distances[1] <= 8)
            & (np.abs(times[0] - times[1]) <= 180)
            & (np.abs(times[0] - nominal) <= 900) & (np.abs(times[1] - nominal) <= 900))
    count = good.reshape(4225, 64).sum(1)
    safe = np.where(good[:, None], tb, 0).reshape(4225, 64, 13)
    mean = safe.sum(1) / count.clip(1)[:, None]
    variance = np.where(good.reshape(4225, 64, 1), (np.nan_to_num(tb).reshape(4225, 64, 13) - mean[:, None]) ** 2, 0).sum(1) / count.clip(1)[:, None]
    features = np.concatenate([mean, np.sqrt(variance), flatx[:, None] / 500, flaty[:, None] / 500], axis=1)
    inside = np.zeros(4225, bool); inside[circle_cells] = True
    valid = ((count >= 52) & inside).reshape(65, 65)
    return features.reshape(65, 65, 28).astype(np.float32), valid, dict(
        datasets_read=sorted(accessed), channels=channels, nominal_AHI_epoch=nominal,
        nominal_timing_proxy=True, radar_or_type_fields_read=False)


def audit_training():
    audit = read(HERE / 'teacher/FEATURE_AUDIT.json')
    source = HERE / 'teacher/FEATURES.npz'
    assert sha(source) == audit['feature_sha256']
    with np.load(source, allow_pickle=False) as archive:
        expected_features, expected_valid = archive['features'], archive['feature_valid']
    checks = []
    for index in [0, 88, 176]:
        record = audit['records'][index]
        features, valid, receipt = input_features(record['raw'])
        np.testing.assert_array_equal(features, expected_features[index])
        np.testing.assert_array_equal(valid, expected_valid[index])
        assert receipt['channels'] == record['channels']
        checks.append(dict(index=index, pass_id=record['pass_id'], bitwise_equal=True, **receipt))
    save(HERE / 'PMW_DIAGNOSTIC_INPUT_EQUIVALENCE.json', dict(
        status='PASS_BITWISE_INPUT_ONLY_EQUIVALENCE', checks=checks,
        feature_sha256=sha(source), predictor_sha256=sha(Path(__file__)),
        grid_code_sha256=sha(HERE / 'source/c_grid.py'), fresh_confirmation_opened=False))
    print('PMW_INPUT_EQUIVALENCE_PASS', len(checks), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-training', action='store_true')
    args = parser.parse_args()
    if args.audit_training:
        audit_training()
        return
    equivalence_path = HERE / 'PMW_DIAGNOSTIC_INPUT_EQUIVALENCE.json'
    equivalence = read(equivalence_path)
    assert equivalence['predictor_sha256'] == sha(Path(__file__))
    assert equivalence['grid_code_sha256'] == sha(HERE / 'source/c_grid.py')
    selection_path = HERE.parent / 'design/DEVELOPMENT_SELECTION.json'
    assert selection_path.exists(), 'Complete and freeze all development selection first'
    supplement_path = HERE.parent / 'design/PMW_DIAGNOSTIC_SUPPLEMENT.json'
    assert supplement_path.exists(), 'Freeze the descriptive diagnostic definition first'
    manifest_path = HERE / 'source/FINAL_MANIFEST.json'
    manifest = read(manifest_path)
    assert manifest['data_state'] == 'COMPLETE'
    teacher_path = HERE / 'teacher/PSEUDO_LOCK.json'
    teacher = read(teacher_path)
    output = HERE / 'teacher_confirmation_diagnostic'
    output.mkdir(exist_ok=True)
    assert not (output / 'READY.json').exists(), 'Completed diagnostic is immutable'
    models, checkpoints = [], []
    for fold in range(5):
        path = HERE / 'teacher' / f'TEACHER_fold{fold}.pt'
        assert sha(path) == teacher['models'][fold]['checkpoint_sha256']
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        model = torch.nn.Sequential(torch.nn.Linear(28, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4)).eval()
        model.load_state_dict(checkpoint['model'], strict=True)
        models.append((model, checkpoint['mean'], checkpoint['std'], checkpoint['temperature']))
        checkpoints.append(dict(fold=fold, path=str(path), sha256=sha(path)))
    plan = dict(status='FROZEN_BEFORE_FRESH_PMW_DIAGNOSTIC_PREDICTIONS',
                selection_sha256=sha(selection_path), supplement_sha256=sha(supplement_path),
                source_manifest_sha256=sha(manifest_path), teacher_lock_sha256=sha(teacher_path),
                equivalence_sha256=sha(equivalence_path), predictor_sha256=sha(Path(__file__)),
                model_checkpoints=checkpoints, combination='Equal five-fold calibrated probability mean',
                purpose='Descriptive PMW comparator on common valid support; not an upper bound, selection candidate or deployed IR model')
    save(output / 'PLAN.json', plan)
    probabilities, validity, records = [], [], []
    started = time.perf_counter()
    for index, row in enumerate(manifest['rows']):
        raw = HERE / 'source' / row['raw_reference_file']
        assert sha(raw) == row['raw_reference_sha256']
        features, valid, receipt = input_features(raw)
        probability = np.zeros((4, 65, 65), dtype=np.float32)
        with torch.inference_mode():
            for model, mean, std, temperature in models:
                tensor = torch.from_numpy(((features.reshape(4225, 28) - mean) / std).astype(np.float32))
                probability += (model(tensor) / temperature).softmax(1).numpy().T.reshape(4, 65, 65) / 5
        probability[:, ~valid] = .25
        np.testing.assert_allclose(probability.sum(0), 1, atol=3e-6, rtol=0)
        assert np.isfinite(probability).all()
        probabilities.append(probability); validity.append(valid)
        records.append(dict(pass_id=row['pass_id'], storm=row['storm'], raw_file_sha256=sha(raw),
                            valid_cells=int(valid.sum()), **receipt))
        if (index + 1) % 10 == 0:
            print('PMW_DIAGNOSTIC_PASS', index + 1, flush=True)
    path = output / 'PREDICTIONS.npz'
    np.savez_compressed(path, probability=np.stack(probabilities), feature_valid=np.stack(validity),
                        pass_id=np.array([row['pass_id'] for row in records]),
                        storm=np.array([row['storm'] for row in records]), class_order=np.array([0, 1, 2, 4]))
    save(output / 'READY.json', dict(status='COMPLETE_FROZEN_INPUT_ONLY_PMW_DIAGNOSTIC',
                                    records=records, prediction_sha256=sha(path), plan_sha256=sha(output / 'PLAN.json'),
                                    seconds=time.perf_counter() - started, fresh_reference_categories_or_masks_read=False))
    print('PMW_DIAGNOSTIC_COMPLETE', len(records), time.perf_counter() - started, flush=True)


if __name__ == '__main__':
    main()

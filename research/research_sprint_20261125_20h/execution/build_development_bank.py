"""Build a C-local bank from the already-exposed previous 20-storm cohort.

All external source files are read-only and hash checked. This script has no
path to the new confirmation reference, and does not acquire additional data.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def mosaic(cells, values, fill):
    output = np.full((4225, 64), fill, dtype=values.dtype)
    output[cells] = values
    return output.reshape(65, 65, 8, 8).transpose(0, 2, 1, 3).reshape(520, 520)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior-root', type=Path, default=Path('F:/CodexScratch/random_signal_final_round_20261112'))
    args = parser.parse_args()
    destination = HERE / 'development_bank'
    destination.mkdir(exist_ok=True)
    if (destination / 'READY.json').exists():
        prior = read(destination / 'READY.json')
        for name, record in prior['files'].items():
            assert sha(destination / name) == record['sha256'], name
        print('ALREADY_COMPLETE_AND_VERIFIED', flush=True)
        return
    started = time.perf_counter()
    input_ready_path = args.prior_root / 'confirmation_inputs/READY.json'
    reference_ready_path = args.prior_root / 'confirmation_reference/READY.json'
    reference_path = args.prior_root / 'confirmation_reference/REFERENCE.npz'
    input_ready, reference_ready = read(input_ready_path), read(reference_ready_path)
    assert sha(reference_path) == reference_ready['reference_sha256'] == '10a21637b77c1a2cfdc779d8b903e93e7f7b6dadfeb022dff1ba2e3b018980c1'
    records = input_ready['records']
    assert len(records) == 35 and len({record['storm'] for record in records}) == 20
    with np.load(reference_path, allow_pickle=False) as archive:
        reference = {key: archive[key].copy() for key in ['Yclasses', 'storm', 'pass_id', 'tie', 'xy', 'query_classes', 'native_id']}
    assert len(reference['tie']) == 24334
    assert len(np.unique(reference['tie'])) == len(reference['tie'])
    shape_specs = {
        'X': (np.float16, (35, 22, 528, 528)),
        'Y': (np.float32, (35, 4, 65, 65)),
        'M': (np.float32, (35, 65, 65)),
        'NC': (np.uint8, (35, 520, 520)),
        'NID': (np.int32, (35, 520, 520)),
    }
    arrays = {name: np.lib.format.open_memmap(destination / (name + '.npy'), mode='w+', dtype=dtype, shape=shape)
              for name, (dtype, shape) in shape_specs.items()}
    rows = {key: [] for key in ['Yclasses', 'storm', 'pass_id', 'tie', 'xy', 'row_scene', 'row_cell']}
    audit = []
    for index, record in enumerate(records):
        source = args.prior_root / 'confirmation_inputs' / (record['pass_id'] + '.npz')
        assert sha(source) == record['sha256'], source
        with np.load(source, allow_pickle=False) as archive:
            assert str(archive['pass_id']) == record['pass_id'] and str(archive['storm']) == record['storm']
            x = archive['X'].copy()
        assert x.shape == (22, 528, 528) and np.isfinite(x).all()
        selected = reference['pass_id'] == record['pass_id']
        assert selected.any() and (reference['storm'][selected] == record['storm']).all()
        xy = reference['xy'][selected]
        cells = ((xy[:, 1] // 16 + 32) * 65 + xy[:, 0] // 16 + 32).astype(np.int32)
        assert len(np.unique(cells)) == len(cells) and cells.min() >= 0 and cells.max() < 4225
        classes = mosaic(cells, reference['query_classes'][selected], 255)
        native = mosaic(cells, reference['native_id'][selected].astype(np.int32), -1)
        y = np.zeros((4, 4225), dtype=np.float32)
        y[:, cells] = reference['Yclasses'][selected].T
        mask = np.zeros(4225, dtype=np.float32)
        mask[cells] = 1
        count = (classes < 4).reshape(65, 8, 65, 8).sum((1, 3))
        reconstructed = np.stack([(classes == k).reshape(65, 8, 65, 8).sum((1, 3)) / np.maximum(count, 1) for k in range(4)])
        np.testing.assert_allclose(reconstructed, y.reshape(4, 65, 65), atol=1e-6, rtol=0)
        np.testing.assert_array_equal(count > 0, mask.reshape(65, 65) > 0)
        for name, value in [('X', x), ('Y', y.reshape(4, 65, 65)), ('M', mask.reshape(65, 65)), ('NC', classes), ('NID', native)]:
            arrays[name][index] = value
        for key in ['Yclasses', 'storm', 'pass_id', 'tie', 'xy']:
            rows[key].append(reference[key][selected])
        rows['row_scene'].append(np.full(len(cells), index, dtype=np.int32))
        rows['row_cell'].append(cells)
        audit.append(dict(index=index, pass_id=record['pass_id'], storm=record['storm'], group='previous20_exposed_development',
                          rows=len(cells), input_source=str(source), input_sha256=record['sha256'], reconstructed_targets_match=True))
        if (index + 1) % 10 == 0:
            print('DEVELOPMENT_PASS', index + 1, flush=True)
    for array in arrays.values():
        array.flush()
    np.savez_compressed(destination / 'ROWS.npz', **{key: np.concatenate(value) for key, value in rows.items()})
    shutil.copy2(reference_path, destination / 'REFERENCE.npz')
    ready = dict(
        status='COMPLETE_PREVIOUS20_EXPOSED_DEVELOPMENT_BANK', storms=20, passes=35, rows=24334,
        records=audit, previous_input_ready_sha256=sha(input_ready_path), previous_reference_ready_sha256=sha(reference_ready_path),
        previous_reference_sha256=sha(reference_path), builder_sha256=sha(Path(__file__)),
        files={path.name: dict(bytes=path.stat().st_size, sha256=sha(path)) for path in destination.glob('*.np*')},
        seconds=time.perf_counter() - started, new_confirmation_labels_read=False,
        role='Development selection only; not a fresh confirmation set and not used for student or teacher fitting'
    )
    (destination / 'READY.json').write_text(json.dumps(ready, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: ready[key] for key in ['status', 'storms', 'passes', 'rows', 'seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Audit completed IR predictions without opening confirmation targets."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXEC = HERE / 'execution'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    lock_path = EXEC / 'CONFIRMATION_PREDICTIONS_LOCK.json'
    lock = read(lock_path)
    selection_path = EXEC / 'MODEL_SELECTION_LOCK.json'
    selection = read(selection_path)
    full_lock_path = EXEC / 'FULL_RUN_LOCK.json'
    full_lock = read(full_lock_path)
    cv_done = read(EXEC / 'CV_MATRIX_COMPLETE.json')
    full_done = read(EXEC / 'FULL_MATRIX_COMPLETE.json')
    assert cv_done['selection_lock_sha256'] == sha(selection_path)
    assert full_done['full_run_lock_sha256'] == sha(full_lock_path)
    assert full_lock['selection_sha256'] == sha(selection_path) == lock['selection_sha256']
    assert read(HERE / 'design/DEVELOPMENT_SELECTION_AUDIT.json')['execution_selection_sha256'] == sha(selection_path)
    assert lock['protocol_sha256'] == sha(HERE / 'design/EXPERIMENT_PROTOCOL.json')
    assert lock['status'] == 'ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS'
    assert lock['new_confirmation_labels_read'] is False
    assert not (EXEC / 'confirmation_reference/READY.json').exists()
    manifest_path = EXEC / 'source/FINAL_MANIFEST.json'
    meta = read(HERE / 'ROOT_CONFIRMATION_METADATA_AUDIT.json')
    ready_path = EXEC / 'confirmation_inputs/READY.json'
    ready = read(ready_path)
    assert ready['target_labels_or_masks_read'] is False
    assert ready['source_manifest_sha256'] == meta['source_manifest_sha256'] == sha(manifest_path)
    rows = read(manifest_path)['rows']
    members = [(r['pass_id'], r['storm']) for r in rows]
    assert members == [(r['pass_id'], r['storm']) for r in ready['records']]
    assert len(members) == len(set(members)) == 35 and len({s for _,s in members}) == 20
    seeds = [2026111201, 2026111211, 2026111221]
    configs = {'B0', 'L', 'S', 'P', 'F', 'O'}
    jobs = {(c, seeds[0]) for c in configs}
    jobs.update((selection[name]['config'], s) for name in ['baseline','candidate'] for s in seeds[1:])
    assert len(jobs) == 10 and jobs == set(map(tuple, full_lock['jobs']))
    policies = selection['all_model_fullfit_policies']
    expected = {(c, s, policies[c]['epoch'], policies[c]['tta']) for c,s in jobs}
    expected.update((c, seeds[0], 160, 'tta') for c in configs)
    for r in ready['records']:
        f = (EXEC / 'confirmation_inputs' / (r['pass_id']+'.npz')).resolve(strict=True)
        assert f == Path(r['file']).resolve() and sha(f) == r['sha256']
        with np.load(f, allow_pickle=False) as z:
            assert set(z.files) == {'X', 'storm', 'pass_id'}
            assert (str(z['pass_id']), str(z['storm'])) == (r['pass_id'],r['storm'])
    entries = []
    for pred in lock['predictions']:
        c,s,e,tta = (pred[k] for k in ['config','seed','epoch','tta'])
        expected.remove((c,s,e,tta))
        assert pred['new_reference_classes_or_masks_read'] is False
        assert pred['selection_sha256'] == sha(selection_path) and pred['full_run_lock_sha256'] == sha(full_lock_path)
        assert pred['input_ready_sha256'] == sha(ready_path)
        path = (EXEC / 'confirmation_predictions' / f'{c}_seed{s}_epoch{e}_{tta}.npz').resolve(strict=True)
        assert path == Path(pred['file']).resolve() and pred['prediction_sha256'] == sha(path)
        weights = EXEC / 'models' / c / f'seed{s}' / 'full' / f'MODEL_epoch{e}.pt'
        assert pred['model_sha256'] == sha(weights)
        with np.load(path, allow_pickle=False) as z:
            assert set(z.files) == {'pass_id','storm','class_order','fine_prob','fullcell_prob'}
            assert members == list(zip(z['pass_id'].tolist(),z['storm'].tolist()))
            assert z['class_order'].tolist() == [0,1,2,4]
            fine, coarse = z['fine_prob'], z['fullcell_prob']
            assert fine.shape == (35,4,260,260) and coarse.shape == (35,4,65,65)
            for p in [fine, coarse]:
                assert p.dtype == np.float32 and np.isfinite(p).all() and p.min() >= 0
                np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=2e-6)
            diff = np.abs(fine.reshape(35,4,65,4,65,4).mean((3,5))-coarse).max()
            assert diff < 2e-6
        entries.append(dict(file=path.name,sha256=pred['prediction_sha256'],pooling_max_difference=float(diff)))
    assert not expected
    result = dict(status='PASS', predictions_lock_sha256=sha(lock_path),selection_sha256=sha(selection_path),
                  source_manifest_sha256=sha(manifest_path),input_ready_sha256=sha(ready_path),entries=entries,
                  full_fits=len(jobs),storms=20,passes=35,confirmation_targets_read=False)
    (HERE/'ROOT_BLIND_PREDICTION_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()

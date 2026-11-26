"""Convert sealed new IR scenes without opening fresh reference targets.

The numerical converter is reused unchanged from the previous completed round.
An audit rebuilds three previous-cohort inputs and requires bitwise equality.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'research/final_round_20261112/execution'
sys.path.insert(0, str(OLD))
# This script shares a filename with the old one, so load it under an explicit
# name; no old main(), disk guard, acquisition or reference-unseal code is run.
import importlib.util
spec = importlib.util.spec_from_file_location('frozen_prior_input_converter', OLD / 'build_confirmation_inputs.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read_ir(path):
    with np.load(path, allow_pickle=False) as archive:
        forbidden = {'Yclasses', 'Y', 'subcell_joint', 'grid_eligible', 'query_classes', 'native_id'}
        assert not forbidden.intersection(archive.files), 'Reference-derived arrays found in IR-only source'
        return {key: archive[key].copy() for key in archive.files}


def dependency_hashes():
    return {str(path.relative_to(ROOT)): sha(path) for path in [
        OLD / 'build_confirmation_inputs.py',
        ROOT / 'research/problem_research_20261029/control/research_v5_temporal/build_temporal.py',
        ROOT / 'research/problem_research_20261029/control/research_v5_temporal/build_wv_temporal.py',
        ROOT / 'research/problem_research_20261029/control/research_v4_benchmarks/train_scene_unet.py',
        ROOT / 'research/problem_research_20261029/control/research_v6_10h/build_parallax_geometry.py',
    ]}


def audit_previous():
    source = OLD / 'source'
    manifest = read(source / 'FINAL_MANIFEST.json')
    development = read(HERE / 'development_bank/READY.json')
    indices = {record['pass_id']: record['index'] for record in development['records']}
    x = np.load(HERE / 'development_bank/X.npy', mmap_mode='r')
    checks = []
    for index in [0, len(manifest['rows']) // 2, len(manifest['rows']) - 1]:
        row = manifest['rows'][index]
        receipt = read(source / row['source_receipt'])
        raw = source / receipt['file']
        assert sha(raw) == receipt['sha256']
        rebuilt = prior.convert_ir(read_ir(raw), receipt)
        np.testing.assert_array_equal(rebuilt, x[indices[row['pass_id']]])
        checks.append(dict(pass_id=row['pass_id'], ir_scene_sha256=sha(raw), bitwise_identical=True))
    result = dict(status='PASS_PREVIOUS_COHORT_BITWISE_EQUIVALENCE', checks=checks,
                  converter_dependencies=dependency_hashes(), target_labels_or_masks_read=False,
                  audit_scope='Three deterministic previously exposed scenes: first, middle and last')
    save(HERE / 'CONFIRMATION_CONVERTER_EQUIVALENCE.json', result)
    print('CONVERTER_EQUIVALENCE_PASS', len(checks), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-previous', action='store_true')
    parser.add_argument('--incremental', action='store_true')
    args = parser.parse_args()
    if args.audit_previous:
        audit_previous()
        return
    audit_path = HERE / 'CONFIRMATION_CONVERTER_EQUIVALENCE.json'
    audit = read(audit_path)
    assert audit['status'] == 'PASS_PREVIOUS_COHORT_BITWISE_EQUIVALENCE'
    assert audit['converter_dependencies'] == dependency_hashes()
    source = HERE / 'source'
    manifest_path = source / ('READY.json' if args.incremental else 'FINAL_MANIFEST.json')
    if not manifest_path.exists():
        print('WAITING_FOR_SOURCE_MANIFEST', flush=True)
        return
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if not args.incremental:
        assert manifest['data_state'] == 'COMPLETE'
    output = HERE / 'confirmation_inputs'
    output.mkdir(exist_ok=True)
    final_path = output / 'READY.json'
    if final_path.exists():
        frozen = read(final_path)
        assert frozen['source_manifest_sha256'] == manifest_digest
        for record in frozen['records']:
            assert sha(output / Path(record['file']).name) == record['sha256']
        print('ALREADY_COMPLETE_AND_VERIFIED', flush=True)
        return
    records = []
    started = time.perf_counter()
    for row in manifest['rows']:
        receipt = read(source / row['source_receipt'])
        raw = source / receipt['file']
        assert sha(raw) == receipt['sha256']
        destination = output / (row['pass_id'] + '.npz')
        sidecar = destination.with_suffix('.json')
        if destination.exists():
            prior_record = read(sidecar)
            assert prior_record['ir_scene_sha256'] == sha(raw)
            assert prior_record['sha256'] == sha(destination)
        else:
            features = prior.convert_ir(read_ir(raw), receipt)
            np.savez_compressed(destination, X=features, pass_id=np.array(row['pass_id']), storm=np.array(row['storm']))
            save(sidecar, dict(ir_scene_sha256=sha(raw), sha256=sha(destination)))
        records.append(dict(pass_id=row['pass_id'], storm=row['storm'], file=str(destination),
                            sha256=sha(destination), ir_scene_sha256=sha(raw)))
    result = dict(
        status='INCREMENTAL_IR_ONLY' if args.incremental else 'COMPLETE_IR_ONLY_NO_NEW_REFERENCE_READ',
        records=records, passes=len(records), storms=len({record['storm'] for record in records}),
        source_manifest_sha256=manifest_digest, converter_equivalence_sha256=sha(audit_path),
        converter_dependencies=dependency_hashes(), builder_sha256=sha(Path(__file__)),
        target_labels_or_masks_read=False, seconds=time.perf_counter() - started)
    save(output / ('PROGRESS.json' if args.incremental else 'READY.json'), result)
    print(json.dumps({key: result[key] for key in ['status', 'passes', 'storms', 'seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

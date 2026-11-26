"""Portable reproduction adapter around the immutable experiment trainers.

Default: verify the inputs and print the plan, without fitting a model.
Add --run to fit into a new reproduction directory. The archived experiment's
wall-clock deadline and 100 GiB operational floor are replaced by a current
output-space check; scientific losses, partitions, epochs and seeds are reused.
The original experiment files are never overwritten.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = HERE / 'execution'
SEEDS = [2026111201, 2026111211, 2026111221]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_module(path):
    specification = importlib.util.spec_from_file_location('reproduction_' + path.stem, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['student', 'teacher'], default='student')
    parser.add_argument('--config', choices=['C', 'D', 'E', 'I', 'all'], default='all')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--minimum-free-gib', type=float, default=5)
    parser.add_argument('--run', action='store_true', help='Actually fit; omitted by default')
    args = parser.parse_args()
    if args.minimum_free_gib < 1:
        raise ValueError('Keep at least1GiB available for training outputs')
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination = (args.output or ROOT / 'reproductions' / timestamp).resolve()
    if destination == ROOT or destination.is_relative_to(ROOT / 'research') or destination.is_relative_to(ROOT / 'output'):
        raise ValueError('Choose a separate reproduction directory, outside archived research and output')
    configs = ['C', 'D', 'E', 'I'] if args.config == 'all' else [args.config]
    seeds = [args.seed] if args.seed is not None else SEEDS
    original_lock = read(EX / 'STUDENT_LOCK.json')
    revised_lock = read(EX / 'STUDENT_LOCK_v2.json')
    checked = []

    def verify(relative, expected=None):
        path = ROOT / relative
        actual = sha(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Integrity mismatch: {relative}')
        checked.append(dict(path=str(relative), bytes=path.stat().st_size, sha256=actual))
        return path

    if args.stage == 'student':
        for name, expected in original_lock['bank_hashes'].items():
            verify(Path('research/final_round_20261112/execution/bank_local') / name, expected)
        verify(Path('research/final_round_20261112/execution/bank_local/READY.json'))
        for config in configs:
            name = 'train_student.py' if config == 'C' else 'train_student_v2.py'
            verify((EX / name).relative_to(ROOT), (original_lock if config == 'C' else revised_lock)['trainer_sha256'])
        for seed in seeds:
            verify((EX / 'checkpoints' / f'B0_seed{seed}_epoch160.pt').relative_to(ROOT), original_lock['initial_checkpoints'][str(seed)])
        if any(config != 'C' for config in configs):
            pseudo = read(EX / 'teacher/PSEUDO_LOCK.json')
            verify((EX / 'teacher/PSEUDO.npz').relative_to(ROOT), pseudo['file_sha256'])
        if 'I' in configs:
            verify((EX / 'teacher_ir/OOF_PROB.npz').relative_to(ROOT), revised_lock['IR_teacher_probability_sha256'])
    else:
        feature_lock = read(EX / 'teacher/FEATURE_LOCK.json')
        teacher_lock = read(EX / 'teacher/TEACHER_TRAINING_LOCK_v2.json')
        verify((EX / 'teacher/FEATURES.npz').relative_to(ROOT), feature_lock['feature_sha256'])
        verify((EX / 'build_teacher_features.py').relative_to(ROOT), feature_lock['builder_sha256'])
        verify((EX / 'fit_teacher_v2.py').relative_to(ROOT), teacher_lock['teacher_code_sha256'])
        verify(Path('research/final_round_20261112/execution/FOLDS.json'), teacher_lock['folds_sha256'])
    plan = dict(
        status='VERIFIED_REPRODUCTION_PLAN', stage=args.stage, output=str(destination),
        models=[dict(config=config, seed=seed, epochs=40) for config in configs for seed in seeds] if args.stage == 'student' else 'Five fixed200epochCPUteacherfits with independent calibration',
        input_files=checked, adapter_sha256=sha(Path(__file__)),
        scientific_changes=False, operational_changes=['New output directory', 'No expired2026wall-clock deadline', f'Output free-space floor{args.minimum_free_gib:g}GiB'],
        original_artifacts_overwritten=False, will_train=args.run,
        notes='Student reproduction starts from the supplied hash-verified originalB0 checkpoints. Teacher reproduction starts from the supplied verified PMWfeature bank. Raw observations and their reconstruction provenance are documented separately.')
    if not args.run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if destination.exists():
        raise FileExistsError('Use a new output directory for every reproduction')
    destination.mkdir(parents=True)
    work = destination / 'execution'; work.mkdir()
    (destination / 'REPRODUCTION_PLAN.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')

    def copy(relative):
        target = work / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EX / relative, target)

    def guard():
        if shutil.disk_usage(destination).free < args.minimum_free_gib * 2**30:
            raise RuntimeError('Reproduction output-space floor reached')

    os.chdir(ROOT)
    if args.stage == 'student':
        copy(Path('STUDENT_LOCK.json')); copy(Path('STUDENT_LOCK_v2.json'))
        for seed in seeds:
            copy(Path('checkpoints') / f'B0_seed{seed}_epoch160.pt')
        if any(config != 'C' for config in configs):
            for name in ['PSEUDO.npz', 'PSEUDO_LOCK.json']:
                copy(Path('teacher') / name)
        if 'I' in configs:
            copy(Path('teacher_ir/OOF_PROB.npz'))
        for config in configs:
            module = load_module(EX / ('train_student.py' if config == 'C' else 'train_student_v2.py'))
            module.HERE = work
            module.guard = guard
            for seed in seeds:
                guard()
                sys.argv = [module.__file__, '--config', config, '--seed', str(seed)]
                module.main()
    else:
        for name in ['FEATURES.npz', 'FEATURE_AUDIT.json', 'FEATURE_LOCK.json']:
            copy(Path('teacher') / name)
        copy(Path('build_teacher_features.py'))
        design = destination / 'design'; design.mkdir()
        for name in ['IMPLEMENTATION_CONTRACT.json', 'CORE_SUPPLEMENT_V2.json']:
            shutil.copy2(HERE / 'design' / name, design / name)
        module = load_module(EX / 'fit_teacher_v2.py')
        module.HERE = work; module.OUT = work / 'teacher'
        guard(); module.main()
    (destination / 'REPRODUCTION_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE', stage=args.stage, original_artifacts_overwritten=False, plan_sha256=sha(destination / 'REPRODUCTION_PLAN.json')), indent=2), encoding='utf-8')
    print('REPRODUCTION_COMPLETE', destination)


if __name__ == '__main__':
    main()

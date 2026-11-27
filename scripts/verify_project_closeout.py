"""Verify the retained research release without changing frozen results."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, subprocess, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
SPRINT = ROOT / 'research/research_sprint_20261125_20h'

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=ROOT / '.venv-sam31/Scripts/python.exe')
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    steps = []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    jobs = [
        ('model_catalog', ['build_model_catalog.py', '--verify']),
        ('confirmation_replay', ['replay_project.py', '--output', str(target/'confirmation.json')]),
        ('teacher_replay', ['replay_project.py', '--teacher', '--output', str(target/'teacher.json')]),
        ('spatial_replay', ['replay_spatial.py', '--output', str(target/'spatial.json')]),
        ('student_training_inputs', ['reproduce_training.py', '--stage', 'student', '--config', 'all']),
        ('teacher_training_inputs', ['reproduce_training.py', '--stage', 'teacher']),
        ('spatial_training_inputs', ['reproduce_spatial.py', '--stage', 'teacher']),
        ('cpu_sample_inference', ['infer_project.py', '--input', str(SPRINT/'sample/sample_ir_input.npz'), '--output', str(target/'prediction.npz'), '--device', 'cpu']),
    ]
    for label, arguments in jobs:
        arguments[0] = str(SPRINT/arguments[0])
        print('RUNNING', label, flush=True)
        start = datetime.datetime.now(datetime.timezone.utc)
        log = target/(label+'.log')
        with log.open('w', encoding='utf8') as stream:
            result = subprocess.run([str(args.python), '-B', *arguments], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        steps.append(dict(name=label, exit_code=result.returncode, log=log.name, log_sha256=digest(log), seconds=(datetime.datetime.now(datetime.timezone.utc)-start).total_seconds()))
        (target/'STEPS.json').write_text(json.dumps(steps, indent=2), encoding='utf8')
        print('DONE', label, result.returncode, flush=True)
        if result.returncode:
            raise RuntimeError(f'{label} failed; see {log}')
    # Compare a new CPU prediction to the previously validated sample.
    import numpy as np
    with np.load(target/'prediction.npz') as z: actual=z['probability']
    with np.load(SPRINT/'sample/selected_model_prediction.npz') as z: expected=z['probability']
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
    print('VERIFYING portable archive', flush=True)
    release=ROOT/'output/research_sprint_20261125_20h'
    receipt=json.loads((release/'PACKAGE_BUILD.json').read_text(encoding='utf8'))
    archive=release/receipt['file']
    assert digest(archive)==receipt['sha256'], 'Portable archive SHA-256 changed'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        inventory=z.read('Project/PROJECT_CONTENTS.json')
        assert hashlib.sha256(inventory).hexdigest()==receipt['inventory_sha256']
    report=dict(status='PASS', timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), steps=steps,
                prediction_max_absolute_error=float(np.abs(actual-expected).max()), archive_sha256=receipt['sha256'],
                archive_crc_verified=True, scope='Current frozen model catalog, confirmation/teacher/spatial numerical replay, training input plans, CPU sample inference, portable archive integrity. Historical external junction targets and a full retraining sweep are not tested by this command.')
    (target/'VERIFICATION.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()

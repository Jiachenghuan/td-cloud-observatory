"""One capacity-preserving integration of motion registration and fine mixtures."""
from pathlib import Path
import json, subprocess, sys, time

HERE = Path(__file__).resolve().parent
LOG = HERE / 'raw_motion_combination_logs'; LOG.mkdir(exist_ok=True)
assert not (HERE / 'fresh_confirmation_v1/UNSEAL_RECEIPT.json').exists()
while not (HERE / 'information_control_logs/ALL_COMPLETE.json').exists():
    time.sleep(15)
name = 'aligned_coarse_motionraw'
args = ['--architecture', 'native_measure', '--alignment', 'none', '--native-weight', '0',
        '--batch', '2', '--mode', 'wv_motion_aligned_raw']
path = HERE / 'expanded_neural_logs/PLAN.json'; plan = json.loads(path.read_text())
if name not in [n for n, _ in plan['jobs']]:
    plan['jobs'].append([name, args]); plan['controls'].append(name)
    path.write_text(json.dumps(plan, indent=2), encoding='utf8')
if not (LOG / 'ALL_COMPLETE.json').exists():
    with (LOG / 'train.log').open('w', encoding='utf8') as f:
        result = subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'train_expanded.py'),
            '--manifest', str(HERE / 'expanded_v1/formal87/MEMBERSHIP.json'),
            '--name', name, '--geometry', '1', *args], stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Raw motion / fine-mixture combination failed; inspect its log.')
    (LOG / 'ALL_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_RAW_MOTION_FINE_MIXTURE_FIVEFOLD', finished_unix=time.time())))
print('RAW_MOTION_COMBINATION_COMPLETE', flush=True)

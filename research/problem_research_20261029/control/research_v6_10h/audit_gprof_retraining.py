"""Record observed optimization stability of the complete replacement baseline."""
from pathlib import Path
import json, math, hashlib, datetime

HERE = Path(__file__).resolve().parent


def main():
    marker = HERE / 'expanded_neural_logs/COMPLETE_gprof_ce.json'
    result = HERE / 'expanded_v1/formal87/models/gprof_ce/RESULT.json'
    assert marker.exists() and result.exists(), 'All five baseline folds must finish first.'
    log = HERE / 'expanded_neural_logs/gprof_ce.log'
    curves = {}; current = []
    for line in log.read_text(encoding='utf8').splitlines():
        if line.startswith('{'):
            q = json.loads(line)
            if 'epoch' in q and 'loss' in q:
                current.append(q)
        elif line.startswith('EXPANDED_FOLD_COMPLETE gprof_ce '):
            fold = int(line.split()[-1]); assert fold not in curves
            assert current and current[-1]['epoch'] == 160
            assert all(math.isfinite(v['loss']) and v['loss'] >= 0 for v in current)
            assert current[-1]['loss'] < current[0]['loss'], 'Review the baseline training curve.'
            curves[fold] = dict(first=current[0]['loss'], last=current[-1]['loss'],
                                maximum=max(v['loss'] for v in current), logged_curve=current)
            current = []
    assert sorted(curves) == list(range(5))
    p = HERE / 'GPROF_STABILITY_REPAIR.json'; d = json.loads(p.read_text(encoding='utf8'))
    d.update(status='COMPLETE_5FOLD_RETRAINING_OBSERVED_STABLE',
             completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             replacement_curves=curves, replacement_log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
             replacement_result_sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
             interpretation='All five replacement fits completed, every logged loss was finite, and each final loss was lower than its first logged loss. This verifies recovery from the observed collapse, not global optimization optimality.')
    p.write_text(json.dumps(d, indent=2), encoding='utf8')
    print(json.dumps(dict(status=d['status'], folds={k:dict(first=v['first'], last=v['last']) for k,v in curves.items()})), flush=True)


if __name__ == '__main__':
    main()

"""Re-score frozen detections and independently recount matched system results."""
import argparse
from datetime import datetime, timezone
from .common import ROOT, manifest, read_json, save_json
from .teacher_comparison import evaluate_curve, sha256
from .verify_system_metrics import independent_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='runs/pre_reconstruction/fusion_comparison_audit.json')
    args = parser.parse_args()
    m = manifest()
    original = read_json(ROOT / 'runs/teacher_comparison/comparison.json')
    summary = read_json(ROOT / 'runs/pre_reconstruction/evaluation/summary.json')
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  manifest=m['fingerprint'], status='passed',
                  protocol='Frozen per-image predictions re-scored; no new inference, training, or threshold selection.', methods={})
    for detector, key in [('yoloe', 'current_yoloe'), ('fusion', 'fusion_v1')]:
        policy_path = ROOT / f'runs/pre_reconstruction/evaluation/{detector}_finetuned_policy.json'
        policy = read_json(policy_path)
        assert policy['manifest'] == m['fingerprint']
        rows = {}
        for split in ['val', 'test']:
            samples = [s for s in m['samples'] if s['split'] == split]
            targets = [t for t in m['targets'] if t['split'] == split]
            saved = original['methods'][key]['splits'][split]
            path = ROOT / saved['source']
            assert sha256(path) == saved['source_sha256']
            predictions = read_json(path)['predictions']
            scores = evaluate_curve(predictions, samples, targets)
            assert scores == saved['scores']['0.5'], (key, split)
            candidate_path = ROOT / f'runs/pre_reconstruction/evaluation/{detector}_finetuned_{split}_predictions.json'
            candidates = read_json(candidate_path)
            assert {p['sample_id'] for p in candidates} <= {s['id'] for s in samples}
            system = {}
            for mode in ['coverage', 'balanced']:
                counts = independent_counts(candidates, samples, targets,
                    policy[mode + '_detection_threshold'], policy['forecast_threshold'])
                counts['detection_recall'] = counts['detection_tp'] / len(targets)
                for name, value in counts.items():
                    assert abs(value-summary['methods'][detector+'_finetuned'][split][mode][name]) < 1e-10, (detector,split,mode,name)
                system[mode] = counts
            rows[split] = dict(images=len(samples), targets=len(targets), detection=scores, system=system,
                               prediction_sha256=sha256(path), system_prediction_sha256=sha256(candidate_path))
        result['methods'][key] = dict(splits=rows, policy=policy,
                                      policy_sha256=sha256(policy_path))
    out = ROOT / args.output
    save_json(out, result)
    for key, method in result['methods'].items():
        for split, row in method['splits'].items():
            print(key, split, 'AP50', row['detection']['ap101'], 'Recall@5', row['detection']['full_output']['recall'],
                  'balanced F1', row['system']['balanced']['class_aware_f1'], 'FPI', row['system']['balanced']['fpi'])


if __name__ == '__main__':
    main()

"""Evaluate frozen Top-5 systems, selecting operating points only on validation."""
from collections import defaultdict
from datetime import datetime, timezone
import gc

import numpy as np
import torch

from .common import ROOT, manifest, read_json, save_json, match_predictions
from .forecast import load_head, probabilities, metrics
from .forecast_regularized import predict_from_state
from .proposal_detector import file_sha256
from .teacher_comparison import evaluate_curve


def evaluate_system(predictions, samples, targets, forecast_threshold, detection_threshold=0.):
    pred, gt = defaultdict(list), defaultdict(list)
    for p in predictions:
        if p['score'] >= detection_threshold:
            pred[p['sample_id']].append(p)
    for t in targets:
        gt[t['sample_id']].append(t)
    tp = fp = missed_count = correct = 0
    labels, probs, details = [], [], []
    for sample in samples:
        proposals = sorted(pred[sample['id']], key=lambda p: p['score'], reverse=True)
        if len(proposals) > 5:
            raise ValueError('Top-5 budget exceeded')
        matches, missed = match_predictions(proposals, gt[sample['id']], .5)
        missed_count += len(missed)
        for p, t in matches:
            predicted = int(p['probability'] >= forecast_threshold)
            if t is None:
                fp += 1
            else:
                tp += 1
                correct += int(predicted == t['label'])
                labels.append(t['label'])
                probs.append(p['probability'])
            details.append(dict(**p, predicted_label=predicted,
                                matched_target=t['id'] if t else None,
                                true_label=t['label'] if t else None,
                                outcome='false_positive' if t is None else ('correct' if predicted == t['label'] else 'wrong_forecast')))
        details.extend(dict(sample_id=sample['id'], matched_target=t['id'], true_label=t['label'],
                            outcome='missed', box=t['box']) for t in missed)
    wrong = tp - correct
    cfp, cfn = fp + wrong, missed_count + wrong
    return dict(images=len(samples), targets=len(targets), predicted_boxes=tp+fp,
                detection_tp=tp, detection_fp=fp, detection_fn=missed_count,
                detection_recall=tp/max(1, len(targets)), fpi=fp/max(1, len(samples)),
                correct_localization_and_class=correct, wrong_forecast=wrong,
                class_aware_precision=correct/max(1, correct+cfp),
                class_aware_recall=correct/max(1, correct+cfn),
                class_aware_f1=2*correct/max(1, 2*correct+cfp+cfn),
                conditional_forecast=metrics(labels, probs, forecast_threshold),
                detection_threshold=float(detection_threshold), forecast_threshold=float(forecast_threshold),
                details=details)


def select_detection_threshold(predictions, samples, targets, forecast_threshold):
    choices = sorted({0., *(p['score'] for p in predictions)})
    results = [(t, evaluate_system(predictions, samples, targets, forecast_threshold, t)) for t in choices]
    threshold, result = max(results, key=lambda pair: (pair[1]['class_aware_f1'], pair[1]['class_aware_precision'], -pair[0]))
    return threshold, {k:v for k,v in result.items() if k != 'details'}


def main():
    m = manifest()
    out = ROOT / 'runs/pre_reconstruction/evaluation'
    out.mkdir(parents=True, exist_ok=True)
    definitions = [
        ('frozen', 'runs/forecast_dinov3/transformer_seed42/best.pt', 'artifacts/pre_reconstruction', 'runs/forecast_dinov3/transformer_seed42/results.json'),
        ('finetuned', 'runs/finetune_dinov3/transformer_seed42/best.pt', 'artifacts/pre_reconstruction/finetuned', 'runs/finetune_dinov3/transformer_seed42/results.json'),
        ('regularized', 'runs/pre_reconstruction/forecast/selected.json', 'artifacts/pre_reconstruction', 'runs/pre_reconstruction/forecast/results.json'),
    ]
    # Read validation scores only; test scores do not enter this selection.
    quality = {}
    for key, head_path, cache_dir, results_path in definitions:
        if key == 'finetuned':
            val_preds = read_json(ROOT / 'runs/finetune_dinov3/transformer_seed42/val_predictions.json')
            quality[key] = metrics([p['label'] for p in val_preds], [p['probability'] for p in val_preds])['average_precision']
        else:
            quality[key] = read_json(ROOT / results_path)['metrics']['val']['average_precision']
    selected = max(quality, key=quality.get)
    # Choosing a forecast head does not change the already frozen detector.
    summary = dict(manifest=m['fingerprint'], selected_forecast=selected, validation_oracle_ap=quality,
                   model_selection='Highest validation AP on the same 104 GT-centered targets; existing baseline heads retained.',
                   segmentation_status='pending_official_sam31_weights_user_approved_deferral', methods={})
    locked = None
    for name, head_path, cache_dir, _ in definitions:
        if name == 'regularized':
            config = read_json(ROOT / head_path)
            predict = lambda x: predict_from_state(config, x)
            signature = config['feature_signature']
            model = None
        else:
            model, config = load_head(ROOT / head_path)
            predict = lambda x: probabilities(model, x, config['mean'], config['std'])
            signature = config['feature_signature']
        for detector in ('yoloe', 'fusion'):
            cache_path = ROOT / cache_dir / f'features_{detector}.pt'
            cache = torch.load(cache_path, map_location='cpu', weights_only=False)
            assert cache['signature']['base'] == signature
            assert cache['model_commit'] == config['feature_model_commit']
            # Compute validation predictions before deciding the global score threshold.
            val_ids = [i for i,r in enumerate(cache['records']) if r['split'] == 'val']
            vp = predict(cache['features'][val_ids])
            val = [dict(**cache['records'][i], probability=float(p)) for i,p in zip(val_ids, vp)]
            vs = [s for s in m['samples'] if s['split'] == 'val']
            vt = [t for t in m['targets'] if t['split'] == 'val']
            threshold, validation_working_point = select_detection_threshold(val, vs, vt, config['threshold'])
            policy = dict(locked_at_utc=datetime.now(timezone.utc).isoformat(), detector=detector, forecast=name,
                          head=head_path, head_sha256=file_sha256(ROOT / head_path), forecast_threshold=config['threshold'],
                          balanced_detection_threshold=threshold, coverage_detection_threshold=0.,
                          max_proposals=5, threshold_selection='Validation class-aware F1; ties precision then lower threshold.',
                          validation_working_point=validation_working_point,
                          feature_cache_sha256=file_sha256(cache_path), manifest=m['fingerprint'])
            save_json(out / f'{detector}_{name}_policy.json', policy)
            method = dict(policy=policy, splits={})
            for split in ('val', 'test'):
                if split == 'val':
                    predictions = val
                else:
                    ids = [i for i,r in enumerate(cache['records']) if r['split'] == split]
                    ps = predict(cache['features'][ids])
                    predictions = [dict(**cache['records'][i], probability=float(p)) for i,p in zip(ids, ps)]
                samples = [s for s in m['samples'] if s['split'] == split]
                targets = [t for t in m['targets'] if t['split'] == split]
                method['splits'][split] = {
                    'coverage': evaluate_system(predictions, samples, targets, config['threshold']),
                    'balanced': evaluate_system(predictions, samples, targets, config['threshold'], threshold),
                }
                save_json(out / f'{detector}_{name}_{split}_predictions.json', predictions)
            save_json(out / f'{detector}_{name}_results.json', method)
            summary['methods'][f'{detector}_{name}'] = {s: {mode: {k:v for k,v in r.items() if k!='details'}
                      for mode,r in modes.items()} for s,modes in method['splits'].items()}
            if name == selected and detector == 'yoloe':
                recipe = 'runs/yoloe_top5/locked_recipe.json'
                locked = dict(**policy, proposal_recipe=recipe, proposal_recipe_sha256=file_sha256(ROOT/recipe),
                              segmentation=dict(model='SAM 3.1', checkpoint='weights/sam3.1/sam3.1_multiplex.pt',
                                                status='pending_weights', required_for_baseline_B=True),
                              default_mode='coverage', note='Baseline A; SAM 3.1 inference deferred by user. No reconstructed truth.')
            print(detector, name, {s: {mode:round(r['class_aware_f1'],4) for mode,r in modes.items()}
                  for s,modes in summary['methods'][f'{detector}_{name}'].items()}, flush=True)
            del cache
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()
    assert locked is not None
    save_json(ROOT / 'runs/pre_reconstruction/locked_pipeline.json', locked)
    save_json(out / 'summary.json', summary)


if __name__ == '__main__':
    main()

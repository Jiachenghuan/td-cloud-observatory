"""A small, regularized forecasting baseline with genuine OOF crop exposure.

Hyperparameters and temperature use validation only; the test set is scored only
after the checkpoint and operating threshold have been written and locked.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
import torch

from .common import ROOT, save_json, read_json, seed_all
from .forecast import metrics, select_threshold
from .proposal_detector import file_sha256


def summarize_features(x, mode):
    """[batch, oldest..current, feature] -> fixed temporal representation."""
    if isinstance(x, torch.Tensor):
        x = x.float().numpy()
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 7 or not np.isfinite(x).all():
        raise ValueError('Expected finite features [N,7,D]')
    if mode == 'current':
        return x[:, -1]
    if mode == 'mean':
        return x.mean(1)
    if mode == 'temporal':
        return np.concatenate([x[:, -1], x.mean(1), x[:, -1] - x[:, 0]], axis=1)
    raise ValueError(mode)


def event_weights(records):
    """One unit per storm, evenly across targets and their multiple crop views."""
    views = Counter(r['target_id'] for r in records)
    target_storm = {r['target_id']: r['storm_id'] for r in records}
    events = Counter(target_storm.values())
    weights = np.array([1 / (views[r['target_id']] * events[r['storm_id']]) for r in records], dtype=np.float64)
    return weights / weights.mean()


def predict_from_state(state, features, calibrated=True):
    x = summarize_features(features, state['mode']).astype(np.float64)
    z = (x - np.asarray(state['mean'])) / np.asarray(state['scale'])
    logits = z @ np.asarray(state['coef']) + state['intercept']
    return expit(logits / state['temperature'] if calibrated else logits)


def training_data(oracle, oof, add_oof):
    ids = [i for i, r in enumerate(oracle['records']) if r['split'] == 'train']
    x = oracle['features'][ids].float().numpy()
    records = [oracle['records'][i] for i in ids]
    if add_oof:
        ids2 = [i for i, r in enumerate(oof['records']) if r['matched']]
        x = np.concatenate([x, oof['features'][ids2].float().numpy()])
        records += [oof['records'][i] for i in ids2]
    return x, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='runs/pre_reconstruction/forecast')
    args = parser.parse_args()
    seed_all(42)
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'selected.json').exists():
        raise FileExistsError('Completed model already exists; choose another output directory')
    oracle = torch.load(ROOT / 'artifacts/dinov3/features_oracle.pt', map_location='cpu', weights_only=False)
    oof = torch.load(ROOT / 'artifacts/pre_reconstruction/features_oof_bounded.pt', map_location='cpu', weights_only=False)
    assert oof['signature']['base'] == oracle['signature']
    val_ids = [i for i, r in enumerate(oracle['records']) if r['split'] == 'val']
    vx = oracle['features'][val_ids]
    vy = np.array([oracle['records'][i]['label'] for i in val_ids])
    experiments, best_state, best_key = [], None, None
    start = time.time()
    # Same search budget for clean+jitter and clean+jitter+OOF controls.
    for add_oof in (False, True):
        tx, records = training_data(oracle, oof, add_oof)
        ty = np.array([r['label'] for r in records])
        sw = event_weights(records)
        for mode in ('current', 'mean', 'temporal'):
            features = summarize_features(tx, mode)
            scaler = StandardScaler().fit(features, sample_weight=sw)
            z = scaler.transform(features)
            vz = scaler.transform(summarize_features(vx, mode))
            for c in (.0001, .001, .01, .1):
                fit = LogisticRegression(C=c, solver='lbfgs', max_iter=1200, random_state=42)
                fit.fit(z, ty, sample_weight=sw)
                logits = fit.decision_function(vz)
                pv = expit(logits)
                ap = float(average_precision_score(vy, pv))
                loss = float(log_loss(vy, pv, labels=[0, 1]))
                row = dict(oof=add_oof, mode=mode, C=c, train_views=len(ty),
                           val_ap=ap, val_nll=loss, iterations=int(fit.n_iter_[0]))
                experiments.append(row)
                key = (ap, -loss, -c)
                print(row, flush=True)
                if best_key is None or key > best_key:
                    best_key = key
                    best_state = dict(mode=mode, oof=add_oof, C=c, mean=scaler.mean_.tolist(),
                                      scale=scaler.scale_.tolist(), coef=fit.coef_[0].tolist(),
                                      intercept=float(fit.intercept_[0]), temperature=1.,
                                      val_ap_before_calibration=ap, train_views=len(ty))
                state = dict(mode=mode, oof=add_oof, C=c, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                             coef=fit.coef_[0].tolist(), intercept=float(fit.intercept_[0]), temperature=1.)
                save_json(out / 'candidates' / f'{"oof" if add_oof else "jitter"}_{mode}_{c}.json', state)
        del tx, features, z
    # Positive temperature preserves ranking exactly; only probability scale changes.
    uncalibrated = predict_from_state(best_state, vx, calibrated=False)
    eps = 1e-12
    logits = np.log(np.clip(uncalibrated, eps, 1-eps) / np.clip(1-uncalibrated, eps, 1))
    objective = lambda temperature: log_loss(vy, expit(logits / temperature), labels=[0, 1])
    fitted = minimize_scalar(objective, bounds=(.25, 8.), method='bounded')
    best_state['temperature'] = float(fitted.x) if fitted.fun < objective(1.) else 1.
    val_prob = predict_from_state(best_state, vx)
    best_state.update(threshold=select_threshold(vy, val_prob), locked_at_utc=datetime.now(timezone.utc).isoformat(),
                      model='Frozen DINOv3 ViT-B/16 + event-weighted regularized logistic temporal summary',
                      feature_signature=oracle['signature'], feature_model_commit=oracle['model_commit'],
                      selection='Validation oracle-crop AP, ties by NLL; temperature by validation NLL; threshold by validation F1.',
                      training='Original GT+jitter crops, optional event/time-disjoint OOF matched crops. No mask or truth reconstruction.',
                      oof_cache_sha256=file_sha256(ROOT / 'artifacts/pre_reconstruction/features_oof_bounded.pt'))
    save_json(out / 'selected.json', best_state)
    # Only after freezing the selection do we evaluate the existing test set.
    results = dict(experiments=experiments, selected={k: v for k, v in best_state.items() if k not in ('mean','scale','coef','feature_signature')},
                   seconds=time.time()-start, metrics={}, ablation_best_validation={})
    for split in ('val', 'test'):
        ids = [i for i, r in enumerate(oracle['records']) if r['split'] == split]
        x = oracle['features'][ids]
        y = [oracle['records'][i]['label'] for i in ids]
        p = predict_from_state(best_state, x)
        raw = predict_from_state(best_state, x, calibrated=False)
        results['metrics'][split] = metrics(y, p, best_state['threshold'])
        results['metrics'][split+'_uncalibrated'] = metrics(y, raw, .5)
        save_json(out / f'{split}_predictions.json', [dict(target_id=oracle['records'][i]['target_id'],
                  sample_id=oracle['records'][i]['sample_id'], storm_id=oracle['records'][i]['storm_id'],
                  label=int(label), probability=float(prob)) for i, label, prob in zip(ids, y, p)])
    for use_oof in (False, True):
        rows = [r for r in experiments if r['oof'] == use_oof]
        results['ablation_best_validation']['with_oof' if use_oof else 'without_oof'] = max(rows, key=lambda r: (r['val_ap'], -r['val_nll'], -r['C']))
    save_json(out / 'results.json', results)
    print(results['metrics'], flush=True)


if __name__ == '__main__':
    main()

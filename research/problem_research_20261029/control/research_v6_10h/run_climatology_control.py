"""Pre-label, training-only no-IR controls for radial-composition interpretation."""
from pathlib import Path
import json, datetime, hashlib
import numpy as np
import train_multiscale as base

HERE = Path(__file__).resolve().parent
OUT = HERE / 'climatology_v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not (HERE / 'fresh_confirmation_v1/UNSEAL_RECEIPT.json').exists()
    OUT.mkdir(exist_ok=True)
    membership = HERE / 'expanded_v1/formal87/MEMBERSHIP.json'
    manifest = json.loads(membership.read_text())
    protocol = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    role='Descriptive no-IR reference; not a replacement for strong baselines and not added to primary selection or the seven-test family.',
                    methods=['global four-class climatology', 'five fixed 100-km radial-bin four-class climatologies'],
                    fitting='Mean eligible cells within pass/bin, mean passes within storm, mean storms. Require ten cells for a radial pass/bin; fall back to the training global mean if an entire training bin has no support.',
                    folds='Same five original storm folds, with all additional training storms in every training fold.',
                    hyperparameters_tuned=False, membership_sha256=sha(membership), fresh_external_labels_read=False)
    base.save(OUT / 'PROTOCOL.json', protocol)
    with np.load(membership.parent / 'DATA_wv_time_pool_geometry.npz') as z:
        assert str(z['membership_sha256']) == sha(membership)
        y = z['Y'].astype(np.float64).transpose(0, 2, 3, 1).reshape(143, -1, 4)
        mask = z['M'].reshape(143, -1) > 0
        storm = z['storm']; fold = z['fold']
        d = {k[2:]: z[k].copy() for k in z.files if k.startswith('d_')}
        rc = z['row_cell']
    xx, yy = np.meshgrid((np.arange(65) - 32) * 16, (np.arange(65) - 32) * 16)
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    np.testing.assert_array_equal(xy[rc], d['xy'])
    radius = np.linalg.norm(xy, axis=1)
    binid = np.clip((radius // 100).astype(int), 0, 4)

    def fit(train):
        bystorm = []; radial_by_storm = [[] for _ in range(5)]
        for sid in sorted(set(storm[train])):
            ids = [i for i in train if storm[i] == sid]
            bystorm.append(np.mean([y[i, mask[i]].mean(0) for i in ids], axis=0))
            for k in range(5):
                values = [y[i, mask[i] & (binid == k)].mean(0) for i in ids if (mask[i] & (binid == k)).sum() >= 10]
                if values:
                    radial_by_storm[k].append(np.mean(values, axis=0))
        global_mean = np.mean(bystorm, axis=0)
        radial = np.stack([np.mean(v, axis=0) if v else global_mean for v in radial_by_storm])
        np.testing.assert_allclose(radial.sum(1), 1, atol=1e-6)
        return global_mean, radial

    def predict(prior, locations):
        g, r = prior; ids = np.clip((np.linalg.norm(locations, axis=1) // 100).astype(int), 0, 4)
        return {'global': np.tile(g, (len(ids), 1)).astype(np.float32), 'radial': r[ids].astype(np.float32)}

    oof = {k: np.zeros((len(d['Y']), 4), np.float32) for k in ['global', 'radial']}
    for f in range(5):
        take = d['fold'] == f; train = np.flatnonzero(fold != f)
        assert not (set(storm[train]) & set(d['storm'][take]))
        preds = predict(fit(train), d['xy'][take])
        for k in oof:
            oof[k][take] = preds[k]
    full = fit(np.arange(143)); meta = {k: [] for k in ['storm', 'pass_id', 'tie', 'xy']}
    for r in manifest['external_features_only']:
        assert not r['labels_read'] and 'target_file' not in r
        with np.load(r['input_file']) as z:
            for k in meta:
                meta[k].append(z[k].copy())
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    assert len(set(meta['storm'])) == 20 and not (set(meta['storm']) & set(storm))
    pred = predict(full, meta['xy'])
    np.savez_compressed(OUT / 'OOF.npz', **oof, **{k: d[k] for k in ['storm', 'pass_id', 'tie', 'xy']})
    np.savez_compressed(OUT / 'FRESH_EXTERNAL_PREDICTIONS.npz', **pred, **meta)
    base.save(OUT / 'RESULT.json', dict(status='COMPLETE_DEVELOPMENT_ONLY_CLIMATOLOGY',
                                      oof={k: base.old.metrics(d, p) for k, p in oof.items()},
                                      global_prior=full[0].tolist(), radial_priors=full[1].tolist(),
                                      training_storms=len(set(storm)), training_passes=143))
    base.save(OUT / 'PREDICTION_RECEIPT.json', dict(status='COMPLETE_FEATURE_ONLY_PREDICTIONS_BEFORE_FRESH_LABELS',
             created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             prediction_sha256=sha(OUT / 'FRESH_EXTERNAL_PREDICTIONS.npz'),
             protocol_sha256=sha(OUT / 'PROTOCOL.json'), membership_sha256=sha(membership),
             fresh_external_labels_read=False))
    print(json.dumps({k: base.old.metrics(d, p)['macro']['radial_G'] for k, p in oof.items()}), flush=True)


if __name__ == '__main__':
    main()

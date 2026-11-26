"""Evaluate already-frozen no-IR predictions after the principal evaluation."""
from pathlib import Path
import json, hashlib, datetime
import numpy as np
import train_multiscale as base
from organization_diagnostics import evaluate as organization
from secondary_structure import evaluate as secondary
from evaluate_fresh import compare

HERE = Path(__file__).resolve().parent
OUT = HERE / 'climatology_v1'


def main():
    read = lambda p: json.loads(p.read_text(encoding='utf8'))
    receipt = read(OUT / 'PREDICTION_RECEIPT.json')
    fresh = read(HERE / 'fresh_confirmation_v1/RESULT.json')
    opened = read(HERE / 'fresh_confirmation_v1/UNSEAL_RECEIPT.json')
    lock = read(HERE / 'MOTION_SECONDARY_LOCK.json')
    fp = OUT / 'FRESH_EXTERNAL_PREDICTIONS.npz'
    assert receipt['prediction_sha256'] == hashlib.sha256(fp.read_bytes()).hexdigest()
    assert receipt['protocol_sha256'] == hashlib.sha256((OUT / 'PROTOCOL.json').read_bytes()).hexdigest()
    assert receipt['created_utc'] < opened['created_utc']
    with np.load(HERE / 'fresh_confirmation_v1/PREDICTIONS_AND_REFERENCE.npz') as z:
        d = {k: z[k].copy() for k in ['storm', 'pass_id', 'tie', 'xy', 'Y', 'Yclasses']}
    evaluated = {}
    with np.load(fp) as z:
        lookup = {str(t): i for i, t in enumerate(z['tie'])}
        assert len(lookup) == len(d['tie'])
        order = np.array([lookup[str(t)] for t in d['tie']])
        for k in ['storm', 'pass_id', 'tie', 'xy']:
            np.testing.assert_array_equal(d[k], z[k][order])
        for name in ['global', 'radial']:
            p = z[name][order]; assert np.isfinite(p).all()
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            evaluated[name] = dict(composition=base.old.metrics(d, p), organization=organization(d, p), secondary=secondary(d, p))
    candidate = lock['selected_distributional']
    result = dict(status='COMPLETE_DESCRIPTIVE_PRELABEL_CLIMATOLOGY_CONTROL',
                  completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  selected_distributional=candidate, evaluations=evaluated,
                  candidate_vs_climatology={n: compare(fresh['evaluations'][candidate], q) for n, q in evaluated.items()},
                  prediction_receipt_sha256=hashlib.sha256((OUT / 'PREDICTION_RECEIPT.json').read_bytes()).hexdigest(),
                  predictions_precede_reference_open=True,
                  interpretation='No-IR controls measure retrieval skill beyond the average training population. They do not replace strong same-input comparators or add confirmatory hypotheses to the nine-test family.')
    base.save(OUT / 'FRESH_RESULT.json', result)
    print(json.dumps({k: q['composition']['macro']['radial_G'] for k, q in evaluated.items()}), flush=True)
    return result


if __name__ == '__main__':
    main()

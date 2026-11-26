"""Keep checkpoint and augmentation fixed in the fine-neighborhood comparison."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    folder = HERE / 'expanded_v1/formal87/models'
    names = ['aligned_coarse_none', 'aligned_coarse_pointmatched']
    records = {n: {v['key']: v for v in json.loads((folder / n / 'RESULT.json').read_text())['results']} for n in names}
    rng = np.random.default_rng(2026110630); results = {}
    for key in ['40', '40_tta', '80', '80_tta', '160', '160_tta']:
        a = {v['storm']: v for v in records[names[0]][key]['perstorm']}
        b = {v['storm']: v for v in records[names[1]][key]['perstorm']}
        ids = sorted(a); assert ids == sorted(b) and len(ids) == 40
        ix = rng.integers(0, 40, (20000, 40)); row = {}
        for metric in ['radial_G', 'cell_MSE']:
            av = np.array([a[s][metric] for s in ids]); bv = np.array([b[s][metric] for s in ids]); delta = av - bv
            row[metric] = dict(spatial=float(av.mean()), pointwise=float(bv.mean()),
                               spatial_minus_pointwise=float(delta.mean()),
                               relative_reduction=float(1 - av.mean()/bv.mean()),
                               CI95=np.quantile(delta[ix].mean(1), [.025, .975]).tolist())
        results[key] = row
    result = dict(status='COMPLETE_COMMON_CHECKPOINT_NEIGHBORHOOD_CONTROL', results=results,
                  interpretation='Same data, checkpoints, augmentation setting, fine-encoder MACs and nearly identical parameter counts. Original40 development storms, not fresh-test significance.')
    (HERE / 'POINTMATCHED_CHECKPOINT_ANALYSIS.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    return result


if __name__ == '__main__':
    print(json.dumps(main()), flush=True)

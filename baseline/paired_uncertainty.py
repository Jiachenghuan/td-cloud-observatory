"""Cluster bootstrap of the already-locked paired A/B test predictions."""
import numpy as np
from sklearn.metrics import average_precision_score

from .common import ROOT,read_json,save_json,manifest
from .oof_detection import connected_groups


def main():
    root=ROOT/'runs/pre_reconstruction/forecast_regions'
    m=manifest();samples=[s for s in m['samples'] if s['split']=='test'];targets=[t for t in m['targets'] if t['split']=='test']
    groups=connected_groups(samples,targets)
    group_by_sample={sid:i for i,group in enumerate(groups) for sid in group}
    a=read_json(root/'A_test_predictions.json');b=read_json(root/'B_test_predictions.json')
    amap={r['target_id']:r for r in a};bmap={r['target_id']:r for r in b}
    ids=sorted(amap)
    assert set(amap)==set(bmap)=={t['id'] for t in targets}
    y=np.array([amap[i]['label'] for i in ids]);pa=np.array([amap[i]['probability'] for i in ids]);pb=np.array([bmap[i]['probability'] for i in ids])
    membership=np.array([group_by_sample[amap[i]['sample_id']] for i in ids])
    assert all(amap[i]['label']==bmap[i]['label'] for i in ids)
    rng=np.random.default_rng(42);deltas=[];brier=[];skipped=0
    for _ in range(2000):
        counts=np.bincount(rng.integers(0,len(groups),size=len(groups)),minlength=len(groups))
        w=counts[membership]
        if np.sum(w*y)==0 or np.sum(w*(1-y))==0:skipped+=1;continue
        deltas.append(float(average_precision_score(y,pb,sample_weight=w)-average_precision_score(y,pa,sample_weight=w)))
        brier.append(float(np.average((pb-y)**2-(pa-y)**2,weights=w)))
    def summary(values,point):
        return dict(point=float(point),low=float(np.quantile(values,.025)),high=float(np.quantile(values,.975)))
    result=dict(events=len({t['storm_id'] for t in targets}),observation_groups=len(groups),targets=len(ids),
        method='Paired percentile bootstrap of storm/overlapping-hour connected groups; 2000 draws, seed 42',
        valid_replicates=len(deltas),skipped_single_class=skipped,
        delta_ap_B_minus_A=summary(deltas,average_precision_score(y,pb)-average_precision_score(y,pa)),
        delta_brier_B_minus_A=summary(brier,np.mean((pb-y)**2-(pa-y)**2)),
        note='Uncertainty conditional on the fitted models. Does not include retraining variation; not used for model, threshold or prompt selection.')
    save_json(root/'paired_uncertainty.json',result)
    print(result,flush=True)


if __name__=='__main__':main()

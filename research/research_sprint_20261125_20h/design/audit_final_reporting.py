"""Check locked result arithmetic and preserve balanced reporting; no new tests."""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

s = read(HERE/'FINAL_STATISTICS.json')
p = s['primary_comparison']
d = np.asarray(p['storm_differences'], dtype=float)
assert len(d) == s['new_storms'] == 38
assert s['new_passes'] == 66 and s['new_cells'] == 44834
np.testing.assert_allclose(d.mean(), p['mean_difference'], rtol=0, atol=1e-15)
np.testing.assert_allclose(p['candidate_G']-p['baseline_G'], d.mean(), rtol=0, atol=1e-15)
np.testing.assert_allclose(-d.mean()/p['baseline_G'], p['relative_G_reduction'], rtol=0, atol=1e-15)
np.testing.assert_allclose(p['candidate_MSE']/p['baseline_MSE'], p['MSE_ratio'], rtol=0, atol=1e-15)
assert int((d < 0).sum()) == p['storms_improved'] == 28
gate = p['CI95'][1] < 0 and p['relative_G_reduction'] >= .05 and p['MSE_ratio'] <= 1.02
assert gate == p['practical_gate']['all'] == s['final_model_choice']['candidate_adopted']
family = s['mechanism_family']['results']
pv = np.array([r['p_value'] for r in family]); order = np.argsort(pv)
adjusted = np.empty(5); adjusted[order] = np.minimum(1, np.maximum.accumulate(pv[order]*np.arange(5, 0, -1)))
np.testing.assert_allclose(adjusted, [r['p_Holm'] for r in family], rtol=0, atol=1e-15)
assert all(r['Holm_significant'] == (q <= .05) for r,q in zip(family,adjusted))
b = s['primary_evaluations']['baseline']['macro']; e = s['primary_evaluations']['candidate']['macro']
pmw = s['external_PMW_diagnostic']
out = dict(status='LOCKED_RESULTS_REPORTING_AUDIT_PASS', UTC=datetime.now(timezone.utc).isoformat(),
    final_statistics_sha256=sha(HERE/'FINAL_STATISTICS.json'),
    authorization_sha256=sha(HERE.parent/'ANALYSIS_AUTHORIZATION.json'),
    secondary_status=read(HERE/'SPATIAL_EXPLORATION_STATISTICS.json')['status'],
    scope='Arithmetic and reporting audit of authorized frozen results; not independent raw-prediction replay or new hypothesis testing.',
    primary=dict(candidate='E40',comparator='D40',G_reduction_percent=100*p['relative_G_reduction'],
        MSE_reduction_percent=100*(1-p['MSE_ratio']),difference=p['mean_difference'],CI95=p['CI95'],
        p_one_sided=p['signflip']['p_value'],improved_storms=p['storms_improved'],adopted=gate),
    mechanism_Holm=[dict(candidate=r['candidate'],comparator=r['comparator'],difference=r['mean_difference'],p_Holm=r['p_Holm']) for r in family],
    descriptive_tradeoffs=dict(cell_MAE_D=b['cell_MAE'],cell_MAE_E=e['cell_MAE'],cell_MAE_relative_increase=e['cell_MAE']/b['cell_MAE']-1,
        all_four_class_cell_MAE_increased=all(x>y for x,y in zip(e['class_MAE'],b['class_MAE'])),
        all_four_class_cell_MSE_decreased=all(x<y for x,y in zip(e['class_MSE'],b['class_MSE'])),
        shallow_radial_MAE_D=b['radial_class_MAE'][3],shallow_radial_MAE_E=e['radial_class_MAE'][3],
        amplitude_error_D=b['radial_amplitude_error'],amplitude_error_E=e['radial_amplitude_error'],
        centered_shape_error_D=b['centered_radial_shape_error'],centered_shape_error_E=e['centered_radial_shape_error']),
    seed_results=[dict(seed=r['seed'],G_difference=r['difference']['mean_difference'],MSE_difference=r['candidate_MSE']-r['baseline_MSE']) for r in s['seed_robustness']],
    observed_query_G_difference=s['observed_support_diagnostic']['G_difference'],
    PMW_descriptive=dict(common_cells=pmw['retained_cells'],common_passes=pmw['retained_passes'],common_storms=pmw['retained_storms'],
        G={r:pmw[r]['metrics']['macro']['radial_G'] for r in ['PMW','candidate','baseline']}),
    reporting_constraints=[
        'The primary comparator is development-selected D, even though I has lower confirmation G than D. Do not reselect Bstar.',
        'E-I is a predeclared Holm-family contrast and remains favorable, but teacher architecture/calibration differ; no pure modality causality.',
        'Cell MAE and all four class cell MAEs increase, while class MSEs decrease. Shallow-class radial MAE increases. Do not claim universal metric improvement.',
        'Fullcell primary predictions and reference share cells, not identical native query support; observed-query sensitivity agrees.',
        'No off-swath or 2km truth validation, no ground-truth claim, no PMW upper-bound claim.',
        'Spatial teacher improvement remains reused-training-OOF exploration; J was not triggered and has no student performance result.',
        'Intervals condition on fitted models; three seeds are not additional independent storms. The 5% gate is a project adoption threshold.'
    ])
target = HERE/'FINAL_REPORTING_AUDIT.json'
if target.exists():
    old=read(target)
    assert {k:v for k,v in old.items() if k!='UTC'} == {k:v for k,v in out.items() if k!='UTC'}
else:
    target.write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out['primary'],indent=2))

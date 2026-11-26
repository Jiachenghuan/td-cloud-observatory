"""Meaningful synthetic invariants and exposed20 regression; no fresh references."""
import importlib.util, itertools, json, tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import evaluation_core as core
import select_development as selection
import analyze_confirmation as confirmation

HERE=Path(__file__).resolve().parent

def fixture():
    # Three unequal-cell passes in two storms exercise nested weighting.
    count=[10,20,10];pids=np.repeat(['a','b','c'],count);storms=np.repeat(['s1','s1','s2'],count)
    xy=np.tile(np.array([[16*j,0] for j in range(1,6)]*4), (2,1))[:40]
    y=np.tile([.25]*4,(40,1));p=y.copy();p[:10]+=[-.1,.1,0,0];p[10:30]+=[0,0,.2,-.2]
    d=dict(Yclasses=y,storm=storms,pass_id=pids,tie=np.array([f't{i}' for i in range(40)]),xy=xy)
    return d,p

def main():
    checks=[]
    d,p=fixture();ev=core.evaluate(d,p,perpass=True)
    np.testing.assert_allclose(ev['macro']['cell_MSE'],((.005+.02)/2+0)/2,atol=1e-15)
    np.testing.assert_allclose(ev['macro']['radial_G'],((.05+.1)/2+0)/2,atol=1e-15)
    checks.append('Nested equal-pass/equal-storm weights, not pooled cells')
    delta=np.array([-.1,.02,-.03])
    stats=np.array([np.mean(np.array(s)*delta) for s in itertools.product([-1,1],repeat=3)])
    for alt in ['lower','two-sided']:
        expected=np.mean(stats<=delta.mean()+1e-14) if alt=='lower' else np.mean(np.abs(stats)>=abs(delta.mean())-1e-14)
        assert core.signflip_p(delta,alt)['p_value']==expected
    assert core.signflip_p(np.zeros(3))['p_value']==1
    mc=core.signflip_p(np.arange(25)/100-.2,replicates=4096)
    assert mc==core.signflip_p(np.arange(25)/100-.2,replicates=4096) and mc['draws']==4096
    assert 'Monte Carlo' in mc['method'] and mc['seed']==2026112506
    np.testing.assert_allclose(core.holm([.01,.04,.03,.9,.02]),[.05,.09,.09,.9,.08])
    checks.append('Exact sign-flip enumeration, MC reproducibility/+1, all-zero null and Holm family')
    rows=[dict(config=m,epoch=e,G=.1,MSE=.1) for m,e in selection.POLICIES]
    assert selection.choose(rows)['baseline']['config']=='B0'
    for r in rows:
        if r['config']=='I':r['G']=.07
        if r['config']=='E':r['G']=.06;r['MSE']=.103
    chosen=selection.choose(rows);assert chosen['baseline']['config']=='I' and chosen['candidate']['epoch']==20 and not chosen['development_guard_passed']
    rows[1]['G']=.001;rows[1]['MSE']=.103
    assert selection.choose(rows)['baseline']['config']=='I'
    try:selection.choose(rows[:-1]);raise AssertionError('Partial selection accepted')
    except ValueError:pass
    checks.append('Bstar includes I, exact ties, MSE guards and rejection of partial matrix')
    def tiny(g):return dict(perstorm=[dict(storm=f's{i}',radial_G=g,cell_MSE=.1) for i in range(3)])
    test=core.comparison(tiny(.0009),tiny(.001),replicates=2048)
    assert test['practical_gate']['all'] and test['signflip']['p_value']>.05 and 'absolute_G' not in test['practical_gate']
    checks.append('New5% adoption/CI/MSE gate, no old.005 gate, signflip not substituted for gate')
    cache={}
    for m in selection.CONFIGS:
        for seed in selection.SEEDS:
            q=d['Yclasses']+.8*(p-d['Yclasses']) if m=='E' else p
            cache[(m,seed,160 if m=='B0' else 40)]=dict(full=q,observed=q,full_evaluation=core.evaluate(d,q))
    result=confirmation.compute_statistics(d,cache,dict(baseline=dict(config='I',epoch=40,tta='tta'),candidate=dict(config='E',epoch=40,tta='tta')))
    assert result['mechanism_family']['family_size']==5 and len(result['policy_table'])==5 and len(result['seed_robustness'])==3
    assert result['final_model_choice']['config']=='I' and result['primary_comparison']['CI95'][1]==0
    checks.append('End-to-end pure statistics: ensembles, all five mechanisms, policy table and adoption')
    with tempfile.TemporaryDirectory(dir=HERE,prefix='synthetic_test_') as temp:
        temp=Path(temp);receipt=temp/'unauthorized.json';receipt.write_text('{}')
        try:confirmation.authorize(temp,temp/'nonexistent_reference.npz',receipt);raise AssertionError('Unauthorized access allowed')
        except ValueError as exc:assert 'authorization required' in str(exc)
        # Exercise fine->full and within-cell observed operators on a saved blind file.
        xy=np.array([[16*j,0] for j in range(-5,5)])
        fine=np.zeros((1,4,260,260),np.float32);fine[:,0]=.2;fine[:,1]=.3;fine[:,2]=.1;fine[:,3]=.4
        qclasses=np.tile(np.arange(64)%4,(10,1)).astype(np.int16);qclasses[:,60:]=-1
        ids=np.arange(640).reshape(10,64);ids[qclasses<0]=-1
        ref=dict(Yclasses=np.tile([.25]*4,(10,1)),storm=np.repeat('s',10),pass_id=np.repeat('p',10),tie=np.array([str(i) for i in range(10)]),xy=xy,query_classes=qclasses,native_id=ids)
        path=temp/'blind.npz';np.savez_compressed(path,fine_prob=fine,full_prob=fine.reshape(1,4,65,4,65,4).mean((3,5)),pass_id=['p'],storm=['s'],class_order=[0,1,2,4])
        extracted=confirmation.extract_entry(dict(file=str(path),prediction_sha256=core.sha(path)),ref)
        np.testing.assert_allclose(extracted['full'],np.tile([.2,.3,.1,.4],(10,1)),atol=1e-7)
        np.testing.assert_allclose(extracted['full'],extracted['observed'],atol=1e-15)
    checks.append('Authorization rejected before reference IO; saved blind-field extraction and support pooling')
    bank=HERE.parent/'execution/development_bank'
    with np.load(bank/'ROWS.npz') as z:old={k:z[k].copy() for k in ['Yclasses','storm','pass_id','tie','xy']}
    priorpath=HERE.parents[1]/'final_round_20261112/design/evaluation_core.py'
    spec=importlib.util.spec_from_file_location('prior_frozen_metrics',priorpath);prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
    predicted=next((HERE.parent/'execution/development_predictions').glob('*/seed*/PRED_epoch*.npz'))
    with np.load(predicted) as z:prob=z['tta_full']
    new=core.evaluate(old,prob,perpass=True);previous=prior.evaluate(old,prob,perpass=True)
    assert new==previous
    checks.append('Real exposed20/35pass regression: all metrics exactly equal immutable prior evaluator')
    report=dict(status='PASS',UTC=datetime.now(timezone.utc).isoformat(),checks=checks,real_regression_prediction_sha256=core.sha(predicted),new_confirmation_labels_read=False,test_code_sha256=core.sha(Path(__file__)),analysis_code_hashes={name:core.sha(HERE/name) for name in confirmation.CODE_FILES})
    (HERE/'ANALYSIS_TEST_RESULT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

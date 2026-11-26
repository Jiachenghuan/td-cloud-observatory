"""Regression of the independent replay against the completed prior20-storm result."""
from pathlib import Path
import sys,json,hashlib
sys.dont_write_bytecode=True
import numpy as np
import replay_project as independent
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'design'))
import evaluation_core as frozen

def main():
    old=ROOT/'output/final_round_20261112/_reproduction_check/research/final_round_20261112/execution'
    reference=old/'confirmation_reference/REFERENCE.npz'
    expected=json.loads((ROOT/'research/final_round_20261112/design/FINAL_STATISTICS.json').read_text(encoding='utf8'))
    independent.check(reference,expected['reference_sha256'])
    with np.load(reference) as z:d={k:z[k].copy() for k in ['Yclasses','pass_id','storm','xy']}
    results={};manifest=[]
    for config in ['B0','O']:
        parts=[]
        for seed in independent.SEEDS:
            path=old/'confirmation_predictions'/f'{config}_seed{seed}_epoch160_tta.npz';p=np.full(d['Yclasses'].shape,np.nan,dtype=float)
            with np.load(path) as z:
                fine=z['fine_prob'];pids=z['pass_id']
                for i,pid in enumerate(pids):
                    ix=np.flatnonzero(d['pass_id']==pid);q=fine[i].astype(float);q=np.maximum(q,0);q/=q.sum(0,keepdims=True)
                    grid=q.reshape(4,65,4,65,4).mean((2,4));x=(d['xy'][ix,0]/16+32).astype(int);y=(d['xy'][ix,1]/16+32).astype(int);p[ix]=grid[:,y,x].T
            assert np.isfinite(p).all();parts.append(p);manifest.append(dict(file=str(path.relative_to(ROOT)),sha256=independent.sha(path)))
        result=independent.measures(d['Yclasses'],np.mean(parts,axis=0),d['storm'],d['pass_id'],d['xy']);results[config]=result
        role='baseline' if config=='B0' else 'candidate'
        for r in expected['primary_evaluations'][role]['perstorm']:
            np.testing.assert_allclose(result[r['storm']],[r['radial_G'],r['cell_MSE'],r['soft_CE']],rtol=0,atol=2e-10)
    delta=independent.paired(results['O'],results['B0'])[:,0]
    np.testing.assert_allclose(independent.interval(delta),frozen.bootstrap_difference(delta)['CI95'],rtol=0,atol=2e-10)
    for two_sided in [False,True]:
        np.testing.assert_allclose(independent.signflip(delta,two_sided),frozen.signflip_p(delta,'two-sided' if two_sided else 'lower')['p_value'],rtol=0,atol=2e-10)
    result=dict(status='PASS_INDEPENDENT_REPLAY_ON_PRIOR_REAL20',source_reference_sha256=independent.sha(reference),prediction_manifest=manifest,source_statistics_sha256=independent.sha(ROOT/'research/final_round_20261112/design/FINAL_STATISTICS.json'),replay_code_sha256=independent.sha(HERE/'replay_project.py'),test_code_sha256=independent.sha(Path(__file__)),matched='All20storm G/MSE/CE for both completed prior B0/O ensembles; current fixed-seed bootstrap and both exact sign-flip alternatives',new_confirmation_read=False,current_student_development_comparison_read=False)
    (HERE/'INDEPENDENT_REPLAY_PRIOR_REGRESSION.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    (HERE/'ROOT_ANALYSIS_REPLAY_LOCK.json').write_text(json.dumps(dict(status='TESTED_INDEPENDENT_REPLAY_FROZEN_BEFORE_FRESH_REFERENCE_ACCESS',replay_code_sha256=result['replay_code_sha256'],test_receipt_sha256=independent.sha(HERE/'INDEPENDENT_REPLAY_PRIOR_REGRESSION.json'),design_evaluator_imported_by_replay=False,new_confirmation_read=False),indent=2),encoding='utf8')
    print(result['status'])

if __name__=='__main__':main()

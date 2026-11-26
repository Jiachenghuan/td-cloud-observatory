"""Independent descriptive replay for the optional, frozen J exploration.

No primary selection changes and no significance tests. With no triggered J,
this returns the recorded terminal state without opening a reference file.
"""
from pathlib import Path
import argparse,json,sys
sys.dont_write_bytecode=True
import numpy as np
from replay_project import read,sha,check,measures,paired,interval,SEEDS
HERE=Path(__file__).resolve().parent;EX=HERE/'execution';DES=HERE/'design'

def extract(entry,d):
    path=EX/'confirmation_predictions'/entry['config']/f'seed{entry["seed"]}'/f'PRED_epoch{entry["epoch"]}.npz'
    check(path,entry['prediction_sha256']);check(path.with_suffix('.json'),entry['sidecar_sha256'])
    result=np.full(d['Yclasses'].shape,np.nan)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
        for scene,pid in enumerate(z['pass_id']):
            take=np.flatnonzero(d['pass_id']==pid)
            assert (d['storm'][take]==z['storm'][scene]).all()
            fine=z['fine_prob'][scene].astype(float)
            assert np.isfinite(fine).all() and fine.min()>=-1e-7
            np.testing.assert_allclose(fine.sum(0),1,rtol=0,atol=2e-5)
            fine=np.maximum(fine,0);fine/=fine.sum(0,keepdims=True)
            grid=fine.reshape(4,65,4,65,4).mean((2,4))
            x=(d['xy'][take,0]/16+32).astype(int);y=(d['xy'][take,1]/16+32).astype(int)
            result[take]=grid[:,y,x].T
    assert np.isfinite(result).all()
    return result

def replay():
    stats=read(DES/'SPATIAL_EXPLORATION_STATISTICS.json')
    lockpath=DES/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json'
    check(lockpath,stats['companion_lock_sha256']);lock=read(lockpath)
    check(DES/'SPATIAL_EXPLORATION_DECISION.json',lock['decision_sha256'])
    if not lock['trigger_J']:
        assert stats['status']=='NO_J_ANALYSIS_NOT_TRIGGERED' and stats['new_confirmation_reference_read'] is False
        assert not lock['predictions']
        return dict(status='PASS_TERMINAL_NO_J_REPLAY',new_confirmation_reference_read=False,decision_status=lock['decision_status'])
    assert stats['status']=='COMPLETE_EXPLORATORY_J40_STATISTICS'
    check(DES/'CONFIRMATION_PREDICTIONS_LOCK.json',lock['core_predictions_lock_sha256'])
    check(DES/'DEVELOPMENT_SELECTION.json',lock['selection_sha256'])
    core=read(DES/'CONFIRMATION_PREDICTIONS_LOCK.json');selection=read(DES/'DEVELOPMENT_SELECTION.json')
    reference=EX/'confirmation_reference/REFERENCE.npz';check(reference,stats['reference_sha256'])
    with np.load(reference) as z:d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','xy']}
    base=selection['baseline'];policies={('J',40),('E',40),(base['config'],base['epoch'])}
    entries={(e['config'],e['seed'],e['epoch']):e for e in core['predictions']+lock['predictions']}
    evaluated={};seed_evaluated={}
    for model,epoch in sorted(policies):
        probabilities=[]
        for seed in SEEDS:
            p=extract(entries[(model,seed,epoch)],d);probabilities.append(p)
            seed_evaluated[(model,seed,epoch)]=measures(d['Yclasses'],p,d['storm'],d['pass_id'],d['xy'])
        ev=measures(d['Yclasses'],np.mean(probabilities,axis=0),d['storm'],d['pass_id'],d['xy'])
        expected=stats['policy_evaluations'][f'{model}_{epoch}']['full']['perstorm']
        for row in expected:np.testing.assert_allclose(ev[row['storm']],[row['radial_G'],row['cell_MSE'],row['soft_CE']],rtol=0,atol=2e-10)
        evaluated[(model,epoch)]=ev
    comparisons={}
    for name,policy in [('E40',('E',40)),('Bstar',(base['config'],base['epoch']))]:
        delta=paired(evaluated[('J',40)],evaluated[policy]);expected=stats['comparisons'][name];row={}
        for i,key in enumerate(['G_difference','MSE_difference','soft_CE_difference']):
            ci=interval(delta[:,i]);mean=float(delta[:,i].mean())
            np.testing.assert_allclose([mean,*ci],[expected[key]['mean_difference'],*expected[key]['CI95']],rtol=0,atol=2e-10)
            row[key]=dict(mean_difference=mean,CI95=ci.tolist())
        comparisons[name]=row
    for row in stats['seed_robustness']:
        for expected in row['J']['perstorm']:
            value=seed_evaluated[('J',row['seed'],40)][expected['storm']]
            np.testing.assert_allclose(value,[expected['radial_G'],expected['cell_MSE'],expected['soft_CE']],rtol=0,atol=2e-10)
    return dict(status='PASS_INDEPENDENT_EXPLORATORY_J_REPLAY',storms=len(evaluated[('J',40)]),comparisons=comparisons,all_policy_and_J_seed_storm_G_MSE_CE_matched=True,new_confirmation_reference_read=True,reference_sha256=sha(reference),design_evaluator_imported=False,primary_analysis_changed=False,p_values_computed=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    result=replay();result.update(replay_code_sha256=sha(Path(__file__)),independent_metric_code_sha256=sha(HERE/'replay_project.py'),statistics_sha256=sha(DES/'SPATIAL_EXPLORATION_STATISTICS.json'))
    if args.output:
        if args.output.exists():raise FileExistsError('Preserve earlier replay receipt')
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

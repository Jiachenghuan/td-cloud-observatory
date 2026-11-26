"""Frozen initial30 and repetition20 CV fits; no additional scientific searches."""
import argparse,json,time
import numpy as np
import train_round as t

def aggregate(config,seed,rows,lock):
    folder=t.OUT/config/f'seed{seed}';out={f'epoch{ep}_{tta}_{op}':np.full((len(rows['tie']),4),np.nan,np.float32) for ep in lock['checkpoints'] for tta in ['identity','tta'] for op in ['full','observed']}
    for fold in range(5):
        take=np.array([lock['folds'][str(s)]==fold for s in rows['storm']])
        for ep in lock['checkpoints']:
            with np.load(folder/f'fold{fold}'/f'PRED_epoch{ep}.npz') as z:
                for key in ['tie','storm','pass_id','xy']:np.testing.assert_array_equal(z[key],rows[key][take])
                for tta in ['identity','tta']:
                    for op in ['full','observed']:out[f'epoch{ep}_{tta}_{op}'][take]=z[f'{tta}_{op}']
    scores=[]
    for ep in lock['checkpoints']:
        for tta in ['identity','tta']:
            for op in ['full','observed']:
                pred=out[f'epoch{ep}_{tta}_{op}'];assert np.isfinite(pred).all()
                scores.append(dict(config=config,seed=seed,epoch=ep,tta=tta,operator=op,**t.metrics(rows,pred)))
    np.savez_compressed(folder/'OOF.npz',**out,**{k:rows[k] for k in ['tie','storm','pass_id','xy']},class_order=np.array([0,1,2,4]))
    result=dict(status='COMPLETE_FIVE_FOLD_OOF',config=config,seed=seed,rows=len(rows['tie']),scores=scores,oof_sha256=t.sha(folder/'OOF.npz'),training_lock_sha256=t.sha(t.HERE/'TRAINING_LOCK.json'))
    t.save(folder/'OOF_RESULT.json',result)
    index_path=t.HERE/'OOF_INDEX.json';index=t.read(index_path) if index_path.exists() else dict(reference_file=str((t.BANK/'ROWS.npz').resolve()),training_lock_sha256=t.sha(t.HERE/'TRAINING_LOCK.json'),records=[])
    index['records']=[r for r in index['records'] if (r['model'],r['seed'])!=(config,seed)]
    for ep in lock['checkpoints']:
        for tta in ['identity','tta']:index['records'].append(dict(model=config,seed=seed,policy=f'{ep}_{tta}',file=str((folder/'OOF.npz').resolve()),key_full=f'epoch{ep}_{tta}_full',key_observed=f'epoch{ep}_{tta}_observed',oof_sha256=result['oof_sha256'],oof_result_file=str((folder/'OOF_RESULT.json').resolve()),oof_result_sha256=t.sha(folder/'OOF_RESULT.json')))
    t.save(index_path,index);return result

def policy_key(s):return (s['macro']['radial_G'],s['macro']['cell_MSE'],s['epoch'],0 if s['tta']=='identity' else 1)
def compact(s):return {k:s[k] for k in ['config','seed','epoch','tta','operator','macro']}

def freeze_selection(lock):
    dest=t.HERE/'MODEL_SELECTION_LOCK.json'
    if dest.exists():return t.read(dest)
    amendment=t.read(t.HERE.parent/'SELECTION_AMENDMENT.json')
    assert amendment['original_training_lock_sha256']==t.sha(t.HERE/'TRAINING_LOCK.json')
    assert amendment['original_protocol_sha256']==t.sha(t.HERE.parent/'design/EXPERIMENT_PROTOCOL.json')
    seed=lock['seeds'][0];allresults={c:t.read(t.OUT/c/f'seed{seed}'/'OOF_RESULT.json') for c in lock['initial_models']}
    policies={c:[r for r in result['scores'] if r['operator']=='full'] for c,result in allresults.items()}
    best={c:min(v,key=policy_key) for c,v in policies.items()};b0=best['B0']
    admissible_baselines=[b0]+[s for c in amendment['baseline_pool'] if c!='B0' for s in policies[c] if s['macro']['cell_MSE']<=1.02*b0['macro']['cell_MSE']]
    priority=amendment['baseline_exact_G_tie_priority']
    bstar=min(admissible_baselines,key=lambda s:(s['macro']['radial_G'],priority.index(s['config']),*policy_key(s)[1:]))
    candidate_policies=policies['F']+policies['O'];admissible=[s for s in candidate_policies if s['macro']['cell_MSE']<=1.02*bstar['macro']['cell_MSE']]
    chosen=min(admissible or candidate_policies,key=lambda s:(s['macro']['radial_G'],0 if s['config']=='F' else 1,*policy_key(s)[1:]))
    best[bstar['config']]=bstar;best[chosen['config']]=chosen
    result=dict(status='FROZEN_AFTER_INITIAL30_BEFORE_REPLICAS_AND_NEW_CONFIRMATION_LABELS',baseline=compact(bstar),candidate=compact(chosen),development_guard_passed=bool(admissible),all_model_fullfit_policies={c:compact(s) for c,s in best.items()},repeat_models=[bstar['config'],chosen['config']],seeds=lock['seeds'],selection_data='107 exposed storms only, fullcell G',new_confirmation_labels_read=False,lock_sha256=t.sha(t.HERE/'TRAINING_LOCK.json'),initial_results_sha256={c:t.sha(t.OUT/c/f'seed{seed}'/'OOF_RESULT.json') for c in lock['initial_models']},queue_code_sha256=t.sha(__file__))
    result.update(selection_amendment_sha256=t.sha(t.HERE.parent/'SELECTION_AMENDMENT.json'),baseline_pool=amendment['baseline_pool'],baseline_exact_G_tie_priority=priority)
    t.save(dest,result);print('MODEL_SELECTION_FROZEN',json.dumps(result),flush=True);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['initial','repeats','all'],default='all');args=ap.parse_args()
    t.guard();supplement=t.read(t.HERE/'TRAINING_LOCK_SUPPLEMENT.json')
    assert supplement['original_lock_sha256']==t.sha(t.HERE/'TRAINING_LOCK.json')
    assert supplement['frozen_trainer_sha256']==t.sha(t.HERE/'train_round.py')
    assert supplement['bank_validation_sha256']==t.sha(t.BANK/'VALIDATION.json')
    assert supplement['active_bank_absolute_path']==str(t.BANK.resolve())
    records,a,rows=t.load();lock=t.freeze(records)
    amendment=t.read(t.HERE.parent/'SELECTION_AMENDMENT.json')
    assert amendment['original_training_lock_sha256']==t.sha(t.HERE/'TRAINING_LOCK.json') and amendment['original_protocol_sha256']==t.sha(t.HERE.parent/'design/EXPERIMENT_PROTOCOL.json')
    queue_lock=t.HERE/'QUEUE_LOCK.json'
    if queue_lock.exists():
        q=t.read(queue_lock);assert q['queue_sha256']==t.sha(__file__) and q['selection_amendment_sha256']==t.sha(t.HERE.parent/'SELECTION_AMENDMENT.json')
    else:t.save(queue_lock,dict(status='FROZEN_BEFORE_QUEUE_TAKEOVER',queue_sha256=t.sha(__file__),selection_amendment_sha256=t.sha(t.HERE.parent/'SELECTION_AMENDMENT.json'),training_lock_sha256=t.sha(t.HERE/'TRAINING_LOCK.json'),initial_job_order=[dict(config=c,fold=0) for c in ['B0','F','P','O','S','L']]+[dict(config=c,fold=f) for c in lock['initial_models'] for f in range(1,5)],order_reason='Coordinator engineering schedule: all six complete fold0 first; no partial-result elimination or parameter changes'))
    for done in t.OUT.glob('*/seed*/fold*/RESULT.json'):
        result=t.read(done);plan=t.read(done.parent/'PLAN.json');assert plan['lock_sha256']==t.sha(t.HERE/'TRAINING_LOCK.json')
        for name,rec in result['files'].items():assert t.sha(done.parent/name)==rec['sha256']
    if args.phase in ['initial','all']:
        seed=lock['seeds'][0]
        for config in ['B0','F','P','O','S','L']:
            t.train_one(config,seed,0,records,a,rows,lock)
        for config in lock['initial_models']:
            seed=lock['seeds'][0]
            for fold in range(1,5):t.train_one(config,seed,fold,records,a,rows,lock)
            aggregate(config,seed,rows,lock);print('MODEL_OOF_COMPLETE',config,seed,flush=True)
        selection=freeze_selection(lock)
    else:selection=t.read(t.HERE/'MODEL_SELECTION_LOCK.json')
    if args.phase in ['repeats','all']:
        for config in selection['repeat_models']:
            for seed in lock['seeds'][1:]:
                for fold in range(5):t.train_one(config,seed,fold,records,a,rows,lock)
                aggregate(config,seed,rows,lock);print('REPLICA_OOF_COMPLETE',config,seed,flush=True)
        t.save(t.HERE/'CV_MATRIX_COMPLETE.json',dict(status='COMPLETE_50_FOLD_FITS',selection_lock_sha256=t.sha(t.HERE/'MODEL_SELECTION_LOCK.json'),new_confirmation_labels_read=False,completed_UTC_unix=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        t.save(t.HERE/f'QUEUE_FAILURE_{time.time_ns()}.json',dict(error=repr(e),traceback=traceback.format_exc()));raise

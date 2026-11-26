"""Ten frozen full-development fits and reference-free confirmation predictions."""
import argparse,time,json
import numpy as np
import torch
from torch.nn import functional as F
import train_round as t

def jobs(selection,lock):
    result=[(c,lock['seeds'][0]) for c in lock['initial_models']]
    result += [(c,s) for c in selection['repeat_models'] for s in lock['seeds'][1:]]
    assert len(result)==10 and len(set(result))==10
    return result

def train_full(config,seed,policy,records,a,lock):
    folder=t.OUT/config/f'seed{seed}'/'full';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'RESULT.json').exists():
        previous=t.read(folder/'RESULT.json');plan=t.read(folder/'PLAN.json')
        assert plan['selection_sha256']==t.sha(t.HERE/'MODEL_SELECTION_LOCK.json')
        for name,rec in previous['models'].items():assert t.sha(folder/name)==rec['sha256']
        return
    t.guard();start=time.perf_counter();tr=np.arange(len(records));rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=t.SharedGprof().cuda();counts={s:sum(r['storm']==s for r in records) for s in {r['storm'] for r in records}}
    weights=np.array([1/counts[r['storm']] for r in records],np.float32);weights/=weights.mean()
    prior=np.average(np.array([a['Y'][i].sum((1,2))/a['M'][i].sum() for i in tr]),axis=0,weights=weights)
    with torch.no_grad():net.head[-1].bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=lock['lr'],weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,160,eta_min=.00003)
    t.save(folder/'PLAN.json',dict(config=config,seed=seed,policy=policy,training_lock_sha256=t.sha(t.HERE/'TRAINING_LOCK.json'),selection_sha256=t.sha(t.HERE/'MODEL_SELECTION_LOCK.json'),full_run_lock_sha256=t.sha(t.HERE/'FULL_RUN_LOCK.json'),passes=len(records),storms=len(counts),initial_prior=prior.tolist()))
    t.begin_attempt(config,seed,'full');trace=[];total=0
    for ep in range(1,161):
        t.guard();t.phase_begin('training',180,lock['absolute_gpu_seconds_limit']);net.train();order=rng.permutation(tr);losses=[];gns=[];start_ep=time.perf_counter()
        for j in range(0,len(order),2):
            ids=order[j:j+2];x,y,m,c,n=t.batch_data(a,ids,rng);ww=torch.tensor(weights[ids],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x,return_fine=True)
            loss=(t.objective(z,y,m,c,n,config)*ww).mean();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),5);assert torch.isfinite(gn);opt.step();losses.append(float(loss.detach()));gns.append(float(gn))
        sched.step();torch.cuda.synchronize();elapsed=time.perf_counter()-start_ep;total+=elapsed;t.phase_end('training',elapsed)
        trace.append(dict(epoch=ep,loss=float(np.mean(losses)),gradient_norm_mean=float(np.mean(gns)),gradient_norm_max=float(np.max(gns)),seconds=elapsed,lr=sched.get_last_lr()[0]))
        if ep in {policy['epoch'],160}:
            t.guard();torch.save(dict(model=net.state_dict(),config=config,seed=seed,epoch=ep,fold='full',input_channels=22,selection_sha256=t.sha(t.HERE/'MODEL_SELECTION_LOCK.json'),full_run_lock_sha256=t.sha(t.HERE/'FULL_RUN_LOCK.json')),folder/f'MODEL_epoch{ep}.pt');t.save(folder/'TRAJECTORY.json',trace)
        if ep%10==0:
            progress=dict(status='FULL_TRAINING',config=config,seed=seed,epoch=ep,training_seconds=total,latest=trace[-1]);t.save(t.HERE/'TRAINING_PROGRESS.json',progress);print(json.dumps(progress),flush=True)
    t.save(folder/'RESULT.json',dict(status='COMPLETE_FULL_FIT',config=config,seed=seed,training_seconds=total,prediction_seconds=0,wall_seconds=time.perf_counter()-start,policy=policy,models={p.name:dict(bytes=p.stat().st_size,sha256=t.sha(p)) for p in folder.glob('MODEL*.pt')},new_confirmation_labels_read=False))
    t.LEDGER['attempts'][t.ATTEMPT]['status']='COMPLETE';t.save(t.HERE/'GPU_LEDGER.json',t.LEDGER);del net,opt;torch.cuda.empty_cache()

@torch.no_grad()
def predict_one(config,seed,epoch,tta,inputs,lock):
    model=t.OUT/config/f'seed{seed}'/'full'/f'MODEL_epoch{epoch}.pt';out=t.HERE/'confirmation_predictions';out.mkdir(exist_ok=True);dest=out/f'{config}_seed{seed}_epoch{epoch}_{tta}.npz';receipt=dest.with_suffix('.json')
    if receipt.exists():
        r=t.read(receipt);assert t.sha(dest)==r['prediction_sha256']
        assert t.sha(model)==r['model_sha256'] and t.sha(t.HERE/'confirmation_inputs/READY.json')==r['input_ready_sha256']
        assert t.sha(t.HERE/'MODEL_SELECTION_LOCK.json')==r['selection_sha256'] and t.sha(t.HERE/'FULL_RUN_LOCK.json')==r['full_run_lock_sha256']
        return r
    t.guard();net=t.SharedGprof().cuda();net.load_state_dict(torch.load(model,map_location='cuda',weights_only=False)['model']);net.eval();fine=[];full=[];records=inputs['records'];start=time.perf_counter();t.begin_attempt(config,seed,f'confirmation_{epoch}_{tta}');t.phase_begin('prediction',600,lock['absolute_gpu_seconds_limit'])
    for offset in range(0,len(records),2):
        batch=records[offset:offset+2];xx=[]
        for r in batch:
            assert t.sha(r['file'])==r['sha256']
            with np.load(r['file']) as z:
                assert set(z.files)=={'X','pass_id','storm'}
                assert str(z['pass_id'])==r['pass_id'] and str(z['storm'])==r['storm'];xx.append(z['X'])
        x=torch.tensor(np.stack(xx),device='cuda').float();psum=None
        operations=[(0,False)] if tta=='identity' else [(k,flip) for k in range(4) for flip in [False,True]]
        for k,flip in operations:
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(t.rotate_geometry(x,k,flip),return_fine=True)
            p=z.softmax(1)
            if flip:p=p.flip(-1)
            p=torch.rot90(p,-k,(-2,-1));psum=p if psum is None else psum+p
        p=psum/len(operations);coarse=F.avg_pool2d(p,4);assert torch.isfinite(p).all();torch.testing.assert_close(p.sum(1),torch.ones_like(p[:,0]),atol=2e-6,rtol=0);fine.append(p.cpu().numpy());full.append(coarse.cpu().numpy())
    np.savez_compressed(dest,fine_prob=np.concatenate(fine),fullcell_prob=np.concatenate(full),pass_id=np.array([r['pass_id'] for r in records]),storm=np.array([r['storm'] for r in records]),class_order=np.array([0,1,2,4]))
    elapsed=time.perf_counter()-start;t.phase_end('prediction',elapsed);t.LEDGER['attempts'][t.ATTEMPT]['status']='COMPLETE';t.save(t.HERE/'GPU_LEDGER.json',t.LEDGER)
    r=dict(config=config,seed=seed,epoch=epoch,tta=tta,file=str(dest.resolve()),prediction_sha256=t.sha(dest),model_sha256=t.sha(model),input_ready_sha256=t.sha(t.HERE/'confirmation_inputs/READY.json'),selection_sha256=t.sha(t.HERE/'MODEL_SELECTION_LOCK.json'),full_run_lock_sha256=t.sha(t.HERE/'FULL_RUN_LOCK.json'),passes=len(records),seconds=elapsed,new_reference_classes_or_masks_read=False)
    t.save(receipt,r);del net;torch.cuda.empty_cache();return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['train','predict','all'],default='all');args=ap.parse_args();t.guard();records,a,rows=t.load();lock=t.freeze(records);selection=t.read(t.HERE/'MODEL_SELECTION_LOCK.json')
    supplement=t.read(t.HERE/'TRAINING_LOCK_SUPPLEMENT.json');assert supplement['original_lock_sha256']==t.sha(t.HERE/'TRAINING_LOCK.json') and supplement['bank_validation_sha256']==t.sha(t.BANK/'VALIDATION.json')
    fl=t.HERE/'FULL_RUN_LOCK.json'
    if fl.exists():assert t.read(fl)['full_runner_sha256']==t.sha(__file__)
    else:t.save(fl,dict(full_runner_sha256=t.sha(__file__),training_lock_sha256=t.sha(t.HERE/'TRAINING_LOCK.json'),selection_sha256=t.sha(t.HERE/'MODEL_SELECTION_LOCK.json'),jobs=jobs(selection,lock),new_confirmation_labels_read=False))
    if args.phase in ['train','all']:
        assert (t.HERE/'CV_MATRIX_COMPLETE.json').exists()
        for config,seed in jobs(selection,lock):train_full(config,seed,selection['all_model_fullfit_policies'][config],records,a,lock)
        t.save(t.HERE/'FULL_MATRIX_COMPLETE.json',dict(status='COMPLETE_10_FULL_FITS',full_run_lock_sha256=t.sha(fl),new_confirmation_labels_read=False))
    if args.phase in ['predict','all']:
        assert (t.HERE/'FULL_MATRIX_COMPLETE.json').exists();inputs=t.read(t.HERE/'confirmation_inputs/READY.json');predictions=[]
        for config,seed in jobs(selection,lock):
            policy=selection['all_model_fullfit_policies'][config];predictions.append(predict_one(config,seed,policy['epoch'],policy['tta'],inputs,lock))
            if seed==lock['seeds'][0] and (policy['epoch'],policy['tta'])!=(160,'tta'):predictions.append(predict_one(config,seed,160,'tta',inputs,lock))
        t.save(t.HERE/'CONFIRMATION_PREDICTIONS_LOCK.json',dict(status='ALL_IR_ONLY_PREDICTIONS_FROZEN_BEFORE_REFERENCE_ACCESS',predictions=predictions,selection_sha256=t.sha(t.HERE/'MODEL_SELECTION_LOCK.json'),protocol_sha256=t.sha(t.HERE.parent/'design/EXPERIMENT_PROTOCOL.json'),new_confirmation_labels_read=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        t.save(t.HERE/f'FULL_FAILURE_{time.time_ns()}.json',dict(error=repr(e),traceback=traceback.format_exc()));raise

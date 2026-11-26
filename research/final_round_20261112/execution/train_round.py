"""Single-owner final-round GPU runner, shared inputs, fixed folds and budgets."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
from pathlib import Path
import sys,json,time,hashlib,shutil,argparse,math,traceback
import numpy as np
import torch
from torch.nn import functional as F
from shared_model import SharedGprof,objective,rotate_geometry,supported_log_mean,ROOT,V6
HERE=Path(__file__).resolve().parent;BANK=HERE/'bank_local';OUT=HERE/'models'
sys.path.insert(0,str(V6.parent/'research_v5_temporal'));from train_composition import metrics
sys.path.insert(0,str(ROOT/'research/auto_research'));from persistent_coordinator_disk_guard_v1 import PersistentDiskGate
GATE=PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json')
torch.set_num_threads(2)
LEDGER=None;ATTEMPT=None

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def guard():
    GATE.check()
    assert shutil.disk_usage('F:/').free>=15*2**30,'F disk15GiB floor'
    assert not (ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').exists(),'Persistent disk latch'

def begin_attempt(config,seed,fold):
    global LEDGER,ATTEMPT
    p=HERE/'GPU_LEDGER.json';LEDGER=read(p) if p.exists() else dict(accounting='Completed phase elapsed seconds; interrupted active phases retain conservative reserved seconds',attempts={})
    ATTEMPT=str(time.time_ns());LEDGER['attempts'][ATTEMPT]=dict(config=config,seed=seed,fold=fold,status='ACTIVE',training_seconds=0,prediction_seconds=0,reserved_seconds=0);save(p,LEDGER)

def phase_begin(kind,reserve,limit):
    total=sum(a['training_seconds']+a['prediction_seconds']+a['reserved_seconds'] for a in LEDGER['attempts'].values())
    assert total+reserve<=limit,'GPU budget ceiling including failed/interrupted attempts'
    a=LEDGER['attempts'][ATTEMPT];a.update(active_phase=kind,reserved_seconds=reserve);save(HERE/'GPU_LEDGER.json',LEDGER)

def phase_end(kind,seconds):
    a=LEDGER['attempts'][ATTEMPT];a[kind+'_seconds']+=seconds;a.update(reserved_seconds=0,active_phase=None);save(HERE/'GPU_LEDGER.json',LEDGER)

def load():
    ready=read(BANK/'READY.json');validation=read(BANK/'VALIDATION.json');assert validation['ready_sha256']==sha(BANK/'READY.json')
    for name,record in ready['files'].items():assert sha(BANK/name)==record['sha256'],name
    records=ready['records'];arrays={k:np.load(BANK/(k+'.npy'),mmap_mode='r') for k in ['X','Y','M','NC','NID']}
    with np.load(BANK/'ROWS.npz') as z:rows={k:z[k].copy() for k in z.files}
    rows['Y']=rows['Yclasses'][:,2]
    return records,arrays,rows

def freeze(records):
    protocol=HERE.parent/'design/EXPERIMENT_PROTOCOL.json';p=HERE/'TRAINING_LOCK.json'
    if p.exists():
        lock=read(p)
        for key,path in [('protocol_sha256',protocol),('bank_ready_sha256',BANK/'READY.json'),('folds_sha256',HERE/'FOLDS.json'),('shared_model_sha256',HERE/'shared_model.py'),('trainer_sha256',Path(__file__)),('operational_budget_sha256',HERE.parent/'OPERATIONAL_BUDGET.json')]:assert lock[key]==sha(path),key
        return lock
    rng=np.random.default_rng(20261112);storms=sorted({r['storm'] for r in records});counts={s:sum(r['storm']==s for r in records) for s in storms}
    folds={};totalpasses=np.zeros(5,int);totalstorms=np.zeros(5,int)
    for year in sorted({s[-4:] for s in storms}):
        ordered=list(rng.permutation([s for s in storms if s.endswith(year)]));ordered.sort(key=lambda s:-counts[s]);yearcounts=np.zeros(5,int)
        for s in ordered:
            priorities=[(yearcounts[k],totalpasses[k],totalstorms[k]) for k in range(5)];best=min(priorities);k=int(rng.choice([k for k,v in enumerate(priorities) if v==best]));folds[s]=k;yearcounts[k]+=1;totalpasses[k]+=counts[s];totalstorms[k]+=1
    orbitfold={}
    import re
    for r in records:
        orbit=re.search(r'_GMI_GPM_(\d+)_',r['pass_id'])[1];fold=folds[r['storm']]
        assert orbit not in orbitfold or orbitfold[orbit]==fold;orbitfold[orbit]=fold
    lock=dict(status='FROZEN_BEFORE_FIRST_FORMAL_FIT',protocol_sha256=sha(protocol),bank_ready_sha256=sha(BANK/'READY.json'),batch=2,epochs=160,checkpoints=[40,80,160],seeds=[2026111201,2026111211,2026111221],initial_models=['B0','S','P','F','O','L'],folds=folds,fold_pass_counts=totalpasses.tolist(),fold_storm_counts=totalstorms.tolist(),fold_algorithm='Seed20261112; years ascending, randomly tie-ordered descending passcounts; assign minimum(year stormcount,total passcount,total stormcount) with seeded randomtie',lr=.0003,weight_decay=.001,gradient_clip=5,gpu_budget_seconds=36*3600,storage_new_limit_bytes=28*2**30,batch_benchmark_sha256=sha(HERE/'BATCH_BENCHMARK.json'),shared_model_sha256=sha(HERE/'shared_model.py'),trainer_sha256=sha(Path(__file__)),old20_status='exposed_development',new_confirmation_labels_read=False)
    save(HERE/'FOLDS.json',dict(storm_to_fold=folds,pass_ids=[r['pass_id'] for r in records],pass_fold=[folds[r['storm']] for r in records],fold_pass_counts=totalpasses.tolist(),fold_storm_counts=totalstorms.tolist(),seed=20261112,algorithm=lock['fold_algorithm'],cross_fold_orbit_overlap=False,used_labels_or_model_scores=False))
    lock.update(folds_sha256=sha(HERE/'FOLDS.json'),operational_budget_sha256=sha(HERE.parent/'OPERATIONAL_BUDGET.json'),engineering_reserve_seconds=4*3600,absolute_gpu_seconds_limit=40*3600)
    save(p,lock);return lock

def batch_data(a,ids,rng=None):
    x,y,m,c,n=[torch.from_numpy(np.array(a[k][ids],copy=True)).to('cuda') for k in ['X','Y','M','NC','NID']]
    x=x.float()
    if rng is not None:
        k=int(rng.integers(4));flip=bool(rng.integers(2));x=rotate_geometry(x,k,flip)
        y,m,c,n=[torch.rot90(t,k,(-2,-1)) for t in [y,m,c,n]]
        if flip:y,m,c,n=[t.flip(-1) for t in [y,m,c,n]]
    return x,y,m,c,n

@torch.no_grad()
def predict(net,a,ids,rows,folder,epoch):
    net.eval();take=np.isin(rows['row_scene'],ids);ix=np.flatnonzero(take);out={key:np.empty((len(ix),4),np.float32) for key in ['identity_full','identity_observed','tta_full','tta_observed']}
    global_to_local=np.full(len(rows['row_scene']),-1,int);global_to_local[ix]=np.arange(len(ix));fine=[]
    for start in range(0,len(ids),2):
        selected=ids[start:start+2];x,_,_,c,_=batch_data(a,selected);psum=None;identity=None
        for k in range(4):
            for flip in [False,True]:
                xb=rotate_geometry(x,k,flip)
                with torch.autocast('cuda',dtype=torch.bfloat16):z=net(xb,return_fine=True)
                pp=z.softmax(1)
                if flip:pp=pp.flip(-1)
                pp=torch.rot90(pp,-k,(-2,-1));psum=pp if psum is None else psum+pp
                if k==0 and not flip:identity=pp
        for name,prob in [('identity',identity),('tta',psum/8)]:
            full=F.avg_pool2d(prob,4)
            query=prob.repeat_interleave(2,-2).repeat_interleave(2,-1);known=c<4
            observed=F.avg_pool2d(query*known[:,None],8)/F.avg_pool2d(known[:,None].float(),8).clamp_min(1/64)
            for j,pid in enumerate(selected):
                rowix=np.flatnonzero(rows['row_scene']==pid);cells=rows['row_cell'][rowix];positions=global_to_local[rowix]
                out[name+'_full'][positions]=full[j].reshape(4,-1)[:,cells].T.cpu().numpy();out[name+'_observed'][positions]=observed[j].reshape(4,-1)[:,cells].T.cpu().numpy()
            if epoch==160 and name=='tta':fine.append(prob.cpu().numpy())
    metadata={k:rows[k][take] for k in ['storm','pass_id','tie','xy']}
    np.savez_compressed(folder/f'PRED_epoch{epoch}.npz',**out,**metadata,class_order=np.array([0,1,2,4]))
    if epoch==160:np.savez_compressed(folder/'FINE_epoch160_tta.npz',fine_prob=np.concatenate(fine),scene_index=ids)
    d={k:v[take] for k,v in rows.items()};scores=[]
    for name in ['identity','tta']:
        for operator in ['full','observed']:
            pred=out[name+'_'+operator];assert np.isfinite(pred).all();np.testing.assert_allclose(pred.sum(1),1,atol=2e-6,rtol=0)
            scores.append(dict(epoch=epoch,tta=name,operator=operator,**metrics(d,pred)))
    return scores

def train_one(config,seed,fold,records,a,rows,lock):
    folder=OUT/config/f'seed{seed}'/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'RESULT.json').exists():return read(folder/'RESULT.json')
    guard();start=time.perf_counter();scene_fold=np.array([lock['folds'][r['storm']] for r in records]);tr=np.flatnonzero(scene_fold!=fold);va=np.flatnonzero(scene_fold==fold)
    effective_seed=seed+fold;rng=np.random.default_rng(effective_seed);torch.manual_seed(effective_seed);torch.cuda.manual_seed_all(effective_seed)
    net=SharedGprof().cuda();counts={s:sum(records[i]['storm']==s for i in tr) for s in {records[i]['storm'] for i in tr}}
    w=np.array([1/counts[records[i]['storm']] for i in tr],np.float32);w/=w.mean();wm=dict(zip(tr,w))
    prior=np.average(np.array([a['Y'][i].sum((1,2))/a['M'][i].sum() for i in tr]),axis=0,weights=w)
    with torch.no_grad():net.head[-1].bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=lock['lr'],weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,160,eta_min=.00003)
    save(folder/'PLAN.json',dict(config=config,seed=seed,effective_seed=effective_seed,fold=fold,train_passes=tr.tolist(),validation_passes=va.tolist(),lock_sha256=sha(HERE/'TRAINING_LOCK.json'),initial_prior=prior.tolist(),parameters=sum(p.numel() for p in net.parameters())))
    allscores=[];trace=[];training_seconds=0;prediction_seconds=0;begin_attempt(config,seed,fold)
    for ep in range(1,161):
        guard();phase_begin('training',120,lock['absolute_gpu_seconds_limit']);net.train();order=rng.permutation(tr);losses=[];grads=[];t0=time.perf_counter()
        for j in range(0,len(order),2):
            ids=order[j:j+2];x,y,m,c,n=batch_data(a,ids,rng);weights=torch.tensor([wm[i] for i in ids],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x,return_fine=True)
            parts=objective(z,y,m,c,n,config);loss=(parts*weights).mean();assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),5);assert torch.isfinite(gn);opt.step();losses.append(float(loss.detach()));grads.append(float(gn))
        sched.step();torch.cuda.synchronize();elapsed=time.perf_counter()-t0;training_seconds+=elapsed;phase_end('training',elapsed)
        entry=dict(epoch=ep,loss=float(np.mean(losses)),gradient_norm_mean=float(np.mean(grads)),gradient_norm_max=float(np.max(grads)),seconds=elapsed,lr=sched.get_last_lr()[0]);trace.append(entry)
        if ep in lock['checkpoints']:
            guard();torch.save(dict(model=net.state_dict(),config=config,seed=seed,fold=fold,epoch=ep,input_channels=22,lock_sha256=sha(HERE/'TRAINING_LOCK.json')),folder/f'MODEL_epoch{ep}.pt')
            phase_begin('prediction',600,lock['absolute_gpu_seconds_limit']);t1=time.perf_counter();allscores.extend(predict(net,a,va,rows,folder,ep));pe=time.perf_counter()-t1;prediction_seconds+=pe;phase_end('prediction',pe);save(folder/'TRAJECTORY.json',dict(training=trace,validation=allscores))
        if ep%10==0:
            state=dict(status='TRAINING',config=config,seed=seed,fold=fold,epoch=ep,training_seconds=training_seconds,prediction_seconds=prediction_seconds,elapsed_seconds=time.perf_counter()-start,latest=entry);save(HERE/'TRAINING_PROGRESS.json',state);print(json.dumps(state),flush=True)
    result=dict(status='COMPLETE_FOLD',config=config,seed=seed,fold=fold,training_seconds=training_seconds,prediction_seconds=prediction_seconds,wall_seconds=time.perf_counter()-start,scores=allscores,files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.glob('*.npz')},new_confirmation_labels_read=False)
    save(folder/'RESULT.json',result);LEDGER['attempts'][ATTEMPT]['status']='COMPLETE';save(HERE/'GPU_LEDGER.json',LEDGER);del net,opt;torch.cuda.empty_cache();return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='B0');ap.add_argument('--seed',type=int,default=2026111201);ap.add_argument('--fold',type=int,default=0);args=ap.parse_args()
    guard();records,a,rows=load();lock=freeze(records)
    try:train_one(args.config,args.seed,args.fold,records,a,rows,lock)
    except Exception as e:
        save(HERE/f'FAILURE_{time.time_ns()}.json',dict(config=args.config,seed=args.seed,fold=args.fold,error=repr(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()

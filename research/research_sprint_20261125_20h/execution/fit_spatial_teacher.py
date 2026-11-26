"""Five fixed spatial residual teachers. OUT and guard may be redirected for reproduction."""
import os,sys,time,json,hashlib,traceback,shutil
from pathlib import Path
PROCESS_START=time.perf_counter()
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');sys.dont_write_bytecode=True
import numpy as np,torch
from scipy.optimize import minimize_scalar
from spatial_teacher_model import SpatialResidual,base_mlp
EX=Path(__file__).resolve().parent;ROOT=Path.cwd();SOURCE=EX/'teacher';OUT=EX/'teacher_spatial_probe';BANK=ROOT/'research/final_round_20261112/execution/bank_local';PROTOCOL=EX.parent/'design/SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json'
sys.path.insert(0,str(BANK.parent));from shared_model import rotate_geometry
torch.set_num_threads(2)
START=None;STATE={}
class BudgetFailure(RuntimeError):pass
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def guard():
    if time.perf_counter()-START>=3580 or time.time()>=1795662215:raise BudgetFailure('Spatial teacher allocation cap/science cutoff; no shortened checkpoint')
    if shutil.disk_usage(OUT).free<100*2**30:raise BudgetFailure('C100GiB output-space floor')
def load_x(X,ids):return torch.from_numpy(np.array(X[ids],copy=True)).cuda().float()
@torch.no_grad()
def infer(net,X,ids):
    net.eval();pieces=[]
    for j in range(0,len(ids),4):
        guard();x=load_x(X,ids[j:j+4])
        with torch.autocast('cuda',dtype=torch.bfloat16):delta=net(x)
        assert torch.isfinite(delta).all();pieces.append(delta.cpu().numpy())
    return np.concatenate(pieces)
def evaluate_versions(data,versions):
    sys.path.insert(0,str(EX.parent/'design'));from evaluation_core import evaluate,calibration,canonical_probability
    D=data['D'];idx=np.nonzero(D);scene=idx[0];flat=idx[1]*65+idx[2];axis=np.arange(-32,33)*16;xx,yy=np.meshgrid(axis,axis);xy=np.stack([xx,yy],-1)
    d=dict(Yclasses=canonical_probability(np.moveaxis(data['teacher_target'],1,-1)[D]),storm=data['storm'][scene],pass_id=data['pass_id'][scene],tie=np.array([f'{data["pass_id"][s]}::{c}' for s,c in zip(scene,flat)]),xy=xy[idx[1],idx[2]])
    return {name:dict(metrics=evaluate(d,np.moveaxis(q,1,-1)[D],perpass=True),calibration=calibration(d,np.moveaxis(q,1,-1)[D])) for name,q in versions.items()}
def main():
    global START;START=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);guard();code=read(EX/'SPATIAL_CODE_LOCK.json');protocol=read(PROTOCOL);engineering=read(EX/'teacher_spatial_probe/CPU_ENGINEERING_CHECK.json')
    assert code['protocol_sha256']==sha(PROTOCOL)==engineering['protocol_sha256']
    for name,digest in code['code_hashes'].items():assert sha(EX/name)==digest,name
    assert sha(SOURCE/'PSEUDO_LOCK.json')==protocol['base_teacher']['lock_sha256'];assert sha(SOURCE/'PSEUDO.npz')==protocol['base_teacher']['probability_sha256'];assert sha(SOURCE/'FEATURES.npz')==protocol['base_teacher']['features_sha256'];assert sha(BANK/'X.npy')==protocol['input']['bank_sha256']
    with np.load(SOURCE/'FEATURES.npz') as z:data={k:z[k].copy() for k in z.files}
    with np.load(SOURCE/'PSEUDO.npz') as z:
        original_prob=z['prob'].copy();original_raw=z['uncalibrated_prob'].copy()
        for key in ['D','extension','feature_valid','teacher_target','storm','pass_id','class_order']:np.testing.assert_array_equal(data[key],z[key])
    np.testing.assert_array_equal(data['pass_id'],[r['pass_id'] for r in read(BANK/'READY.json')['records']]);parts=[read(SOURCE/f'TEACHER_fold{k}.json') for k in range(5)];base_hashes={str(k):sha(SOURCE/f'TEACHER_fold{k}.pt') for k in range(5)}
    lock=dict(status='FROZEN_BEFORE_FIRST_SPATIAL_FIT',protocol_sha256=sha(PROTOCOL),code_lock_sha256=sha(EX/'SPATIAL_CODE_LOCK.json'),engineering_check_sha256=sha(EX/'teacher_spatial_probe/CPU_ENGINEERING_CHECK.json'),base_teacher_lock_sha256=sha(SOURCE/'PSEUDO_LOCK.json'),feature_sha256=sha(SOURCE/'FEATURES.npz'),support_target_source_sha256=sha(SOURCE/'PSEUDO.npz'),input_X_sha256=sha(BANK/'X.npy'),bank_ready_sha256=sha(BANK/'READY.json'),base_checkpoint_hashes=base_hashes,partitions=[{key:p[key] for key in ['fold','fit_storms','calibration_storms','heldout_storms']} for p in parts],parameters=engineering['parameters'],seeds=[2026112521+k for k in range(5)],epochs=50,batch=4,GPU_queue_wall_cap_seconds=3600,CPU_threads=2,shared_model_sha256=sha(BANK.parent/'shared_model.py'))
    assert not (OUT/'TEACHER_TRAINING_LOCK.json').exists();save(OUT/'TEACHER_TRAINING_LOCK.json',lock)
    X=np.load(BANK/'X.npy',mmap_mode='r');features=data['features'].reshape(len(X),4225,28);storms=data['storm'];D=data['D'];target=data['teacher_target'];valid=data['feature_valid'];n=len(X)
    versions={key:np.full((n,4,65,65),.25,np.float32) for key in ['PMW_raw','PMW_originalT','joint_raw','joint_originalT','joint_newT']};residual_bank=np.zeros_like(versions['PMW_raw']);models=[];pure_step_seconds=0;torch.cuda.reset_peak_memory_stats()
    Yg=torch.from_numpy(target).cuda();Dg=torch.from_numpy(D).cuda();seen=np.zeros(n,int)
    for fold,part in enumerate(parts):
        guard();fold_start=time.perf_counter();STATE.update(fold=fold,epoch=0,completed_folds=len(models));fit=np.flatnonzero(np.isin(storms,part['fit_storms']));cal=np.flatnonzero(np.isin(storms,part['calibration_storms']));held=np.flatnonzero(np.isin(storms,part['heldout_storms']));assert not set(fit)&set(cal) and not set(held)&(set(fit)|set(cal));assert len(fit)+len(cal)+len(held)==n
        source_checkpoint=SOURCE/f'TEACHER_fold{fold}.pt';base_checkpoint=torch.load(source_checkpoint,map_location='cpu',weights_only=False);base=base_mlp().eval();base.load_state_dict(base_checkpoint['model']);base.requires_grad_(False);assert all(not p.requires_grad for p in base.parameters());base_logits=np.empty((n,4,65,65),np.float32);t=time.perf_counter()
        with torch.no_grad():
            for i in range(n):
                guard();base_logits[i]=base(torch.from_numpy(((features[i]-base_checkpoint['mean'])/base_checkpoint['std']).astype(np.float32))).T.reshape(4,65,65).numpy()
        cache_seconds=time.perf_counter()-t;np.save(OUT/f'BASE_LOGITS_fold{fold}.npy',base_logits);oldT=float(part['temperature'])
        with torch.no_grad():raw=torch.from_numpy(base_logits[held]).softmax(1).numpy();old=(torch.from_numpy(base_logits[held])/oldT).softmax(1).numpy()
        replay_raw=float(np.abs(raw-original_raw[held])[np.broadcast_to(valid[held,None],raw.shape)].max());replay_old=float(np.abs(old-original_prob[held])[np.broadcast_to(valid[held,None],old.shape)].max());assert replay_raw<=2e-6 and replay_old<=2e-6
        seed=2026112521+fold;rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);net=SpatialResidual().cuda();assert sum(p.numel() for p in net.parameters())==engineering['parameters'];Bg=torch.from_numpy(base_logits).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00003)
        counts={s:int((storms[fit]==s).sum()) for s in part['fit_storms']};weights=np.zeros(n,np.float32);weights[fit]=[1/counts[s] for s in storms[fit]];weights[fit]/=weights[fit].mean();trace=[]
        for epoch in range(1,51):
            guard();STATE['epoch']=epoch;net.train();order=rng.permutation(fit);start=time.perf_counter();values=[];epoch_steps=0
            for j in range(0,len(order),4):
                guard();ids=order[j:j+4];x=load_x(X,ids);k=int(rng.integers(4));flip=bool(rng.integers(2));x=rotate_geometry(x,k,flip);basez,y,m=[torch.rot90(v,k,(-2,-1)) for v in [Bg[ids],Yg[ids],Dg[ids]]]
                if flip:basez,y,m=[v.flip(-1) for v in [basez,y,m]]
                step=time.perf_counter()
                with torch.autocast('cuda',dtype=torch.bfloat16):delta=net(x)
                logits=basez.float()+delta.float();perpass=(-(y*logits.log_softmax(1)).sum(1)*m).sum((1,2))/m.sum((1,2));loss=(perpass*torch.from_numpy(weights[ids]).cuda()).mean();assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),5);assert torch.isfinite(gn);opt.step();values.append([float(loss.detach()),float(gn)]);torch.cuda.synchronize();epoch_steps+=time.perf_counter()-step
            sched.step();elapsed=time.perf_counter()-start;pure_step_seconds+=epoch_steps;v=np.mean(values,axis=0);trace.append(dict(epoch=epoch,loss=float(v[0]),gradient_norm=float(v[1]),seconds=elapsed,pure_step_seconds=epoch_steps,lr=sched.get_last_lr()[0]));save(OUT/f'TRACE_fold{fold}.json',trace)
            if epoch%10==0:print('SPATIAL_FOLD',fold,'EPOCH',epoch,'LOSS',float(v[0]),'QUEUE_SECONDS',time.perf_counter()-START,flush=True)
        guard();torch.save(dict(model={k:v.cpu() for k,v in net.state_dict().items()},fold=fold,epoch=50),OUT/f'WEIGHTS_epoch50_fold{fold}.pt');t=time.perf_counter();cal_delta=infer(net,X,cal);cal_joint=base_logits[cal]+cal_delta;cy=target[cal].transpose(0,2,3,1)[D[cal]];cz=cal_joint.transpose(0,2,3,1)[D[cal]];ccounts={s:int((storms[cal]==s).sum()) for s in part['calibration_storms']};cw=np.concatenate([np.full(int(D[i].sum()),1/(len(ccounts)*ccounts[storms[i]]*D[i].sum()),np.float32) for i in cal]);cy=torch.from_numpy(cy);cz=torch.from_numpy(cz);cw=torch.from_numpy(cw)
        def calibration_objective(T):return float((-(cy*(cz/float(T)).log_softmax(1)).sum(1)*cw).sum())
        solution=minimize_scalar(calibration_objective,bounds=(.5,5),method='bounded',options={'xatol':1e-5});assert solution.success;T=float(solution.x);calibration_seconds=time.perf_counter()-t;guard();t=time.perf_counter();held_delta=infer(net,X,held);joint=base_logits[held]+held_delta;residual_bank[held]=held_delta
        with torch.no_grad():
            for name,z,temp in [('PMW_raw',base_logits[held],1),('PMW_originalT',base_logits[held],oldT),('joint_raw',joint,1),('joint_originalT',joint,oldT),('joint_newT',joint,T)]:
                q=(torch.from_numpy(z)/temp).softmax(1).numpy();q=np.where(valid[held,None],q,.25);np.testing.assert_allclose(q.sum(1),1,atol=2e-6);versions[name][held]=q
        seen[held]+=1;prediction_seconds=time.perf_counter()-t;assert sha(source_checkpoint)==base_hashes[str(fold)];checkpoint=OUT/f'TEACHER_fold{fold}.pt';torch.save(dict(model={k:v.cpu() for k,v in net.state_dict().items()},fold=fold,epoch=50,temperature=T,original_temperature=oldT,base_checkpoint_sha256=base_hashes[str(fold)],training_lock_sha256=sha(OUT/'TEACHER_TRAINING_LOCK.json')),checkpoint)
        record=dict(status='COMPLETE_50_EPOCH_FOLD',fold=fold,epoch=50,seed=seed,fit_storms=part['fit_storms'],calibration_storms=part['calibration_storms'],heldout_storms=part['heldout_storms'],temperature=T,original_temperature=oldT,checkpoint_sha256=sha(checkpoint),base_checkpoint_sha256_before=base_hashes[str(fold)],base_checkpoint_sha256_after=sha(source_checkpoint),base_logits_sha256=sha(OUT/f'BASE_LOGITS_fold{fold}.npy'),base_raw_replay_max_abs=replay_raw,base_originalT_replay_max_abs=replay_old,calibration_softCE_raw=calibration_objective(1),calibration_softCE_originalT=calibration_objective(oldT),calibration_softCE_newT=calibration_objective(T),cache_seconds=cache_seconds,training_seconds=sum(r['seconds'] for r in trace),calibration_seconds=calibration_seconds,prediction_seconds=prediction_seconds,total_fold_seconds=time.perf_counter()-fold_start,trace=trace,target_storm_excluded_from_fit_and_calibration=True)
        save(OUT/f'TEACHER_fold{fold}.json',record);models.append(record);STATE['completed_folds']=len(models);del net,opt,sched,Bg;torch.cuda.empty_cache()
    assert (seen==1).all();guard();np.savez_compressed(OUT/'PSEUDO.npz',prob=versions['joint_newT'],joint_raw_prob=versions['joint_raw'],joint_originalT_prob=versions['joint_originalT'],pmw_raw_prob=versions['PMW_raw'],pmw_originalT_prob=versions['PMW_originalT'],residual_logits=residual_bank,**{k:data[k] for k in ['D','extension','feature_valid','teacher_target','storm','pass_id','class_order']})
    metrics=evaluate_versions(data,versions);support=[]
    for i,sid in enumerate(storms):
        for name,mask in [('D',D[i]),('extension',data['extension'][i])]:
            q=versions['joint_newT'][i,:,mask];old=versions['PMW_originalT'][i,:,mask];delta=residual_bank[i,:,mask];support.append(dict(storm=str(sid),pass_id=str(data['pass_id'][i]),support=name,cells=int(mask.sum()),residual_abs_mean=float(np.abs(delta).mean()),residual_abs_max=float(np.abs(delta).max()),probability_change_abs_mean=float(np.abs(q-old).mean()),probability_change_abs_max=float(np.abs(q-old).max()),predicted_composition=q.mean(0).tolist(),mean_entropy=float(-(q*np.log(np.clip(q,1e-12,1))).sum(1).mean())))
    for k,digest in base_hashes.items():assert sha(SOURCE/f'TEACHER_fold{k}.pt')==digest
    elapsed=time.perf_counter()-START;assert elapsed<3600;result=dict(status='COMPLETE_FIVEFOLD_SPATIAL_TEACHER',complete_folds=5,epochs=50,protocol_sha256=sha(PROTOCOL),file_sha256=sha(OUT/'PSEUDO.npz'),metrics=metrics,support_perpass=support,models=models,GPU_queue_wall_seconds=elapsed,pure_step_seconds=pure_step_seconds,process_elapsed_seconds=time.perf_counter()-PROCESS_START,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),base_checkpoint_hashes_unchanged=True,new_confirmation_labels_read=False,old20_development_used_for_fit=False,default_probability_version='joint_newT',OOF_scope='Reused original107 exploration evidence; pseudo-label target storm excluded from fit/calibration; not fresh architecture validation')
    save(OUT/'RESULT.json',result);save(OUT/'PSEUDO_LOCK.json',dict(status='READY_CROSSFITTED_SPATIAL_RESIDUAL',file_sha256=sha(OUT/'PSEUDO.npz'),training_lock_sha256=sha(OUT/'TEACHER_TRAINING_LOCK.json'),protocol_sha256=sha(PROTOCOL),base_teacher_lock_sha256=sha(SOURCE/'PSEUDO_LOCK.json'),models=models,complete_folds=5,epochs=50,new_confirmation_labels_read=False,GPU_queue_wall_seconds=elapsed));print('SPATIAL_READY',elapsed,flush=True)
if __name__=='__main__':
    try:main()
    except Exception as error:
        OUT.mkdir(exist_ok=True);failure=dict(status='INCOMPLETE_BUDGET_FAILURE' if isinstance(error,BudgetFailure) else 'INCOMPLETE_INTEGRITY_FAILURE',error=repr(error),traceback=traceback.format_exc(),progress=STATE,GPU_queue_wall_seconds=0 if START is None else time.perf_counter()-START,new_confirmation_labels_read=False)
        save(OUT/f'FAILURE_{time.time_ns()}.json',failure)
        if not (OUT/'RESULT.json').exists() and not (OUT/'PSEUDO_LOCK.json').exists():save(OUT/'RESULT.json',failure)
        raise

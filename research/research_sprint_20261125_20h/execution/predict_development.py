"""Fixed D4 development inference; no confirmation access."""
import os,sys,json,time,hashlib,argparse
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');sys.dont_write_bytecode=True
import numpy as np,torch
from torch.nn import functional as F
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OLD=ROOT/'research/final_round_20261112/execution';BANK=HERE/'development_bank'
sys.path.insert(0,str(OLD));from shared_model import SharedGprof,rotate_geometry
torch.set_num_threads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@torch.no_grad()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--epoch',type=int,required=True);args=ap.parse_args();out=HERE/'development_predictions'/args.config/f'seed{args.seed}';out.mkdir(parents=True,exist_ok=True);dest=out/f'PRED_epoch{args.epoch}.npz'
 if dest.exists():print('ALREADY_PREDICTED',dest);return
 modelpath=HERE/'checkpoints'/f'B0_seed{args.seed}_epoch160.pt' if args.config=='B0' else HERE/'models'/args.config/f'seed{args.seed}'/f'MODEL_epoch{args.epoch}.pt';start=time.perf_counter();net=SharedGprof().cuda();net.load_state_dict(torch.load(modelpath,map_location='cpu',weights_only=False)['model']);net.eval();X=np.load(BANK/'X.npy',mmap_mode='r');NC=np.load(BANK/'NC.npy',mmap_mode='r')
 with np.load(BANK/'ROWS.npz') as z:rows={k:z[k].copy() for k in z.files}
 full=np.empty((len(rows['storm']),4),np.float32);observed=full.copy()
 for i in range(0,len(X),2):
  ids=np.arange(i,min(i+2,len(X)));x=torch.from_numpy(np.array(X[ids],dtype=np.float32)).cuda();known=torch.from_numpy(np.array(NC[ids]<4)).cuda();psum=None
  for k in range(4):
   for flip in [False,True]:
    with torch.autocast('cuda',dtype=torch.bfloat16):pp=net(rotate_geometry(x,k,flip),return_fine=True).softmax(1)
    if flip:pp=pp.flip(-1)
    pp=torch.rot90(pp,-k,(-2,-1));psum=pp if psum is None else psum+pp
  prob=psum/8;fp=F.avg_pool2d(prob,4);query=prob.repeat_interleave(2,-2).repeat_interleave(2,-1);op=F.avg_pool2d(query*known[:,None],8)/F.avg_pool2d(known[:,None].float(),8).clamp_min(1/64)
  for j,scene in enumerate(ids):
   take=np.flatnonzero(rows['row_scene']==scene);cells=rows['row_cell'][take];full[take]=fp[j].reshape(4,-1)[:,cells].T.cpu().numpy();observed[take]=op[j].reshape(4,-1)[:,cells].T.cpu().numpy()
 np.testing.assert_allclose(full.sum(1),1,atol=2e-6);np.testing.assert_allclose(observed.sum(1),1,atol=2e-6)
 np.savez_compressed(dest,tta_full=full,tta_observed=observed,**{k:rows[k] for k in ['storm','pass_id','tie','xy']},class_order=np.array([0,1,2,4]))
 report=dict(status='COMPLETE',config=args.config,seed=args.seed,epoch=args.epoch,checkpoint_sha256=sha(modelpath),bank_ready_sha256=sha(BANK/'READY.json'),prediction_sha256=sha(dest),predictor_sha256=sha(Path(__file__)),seconds=time.perf_counter()-start,new_confirmation_labels_read=False)
 dest.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()

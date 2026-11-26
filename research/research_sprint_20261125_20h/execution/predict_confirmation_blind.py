"""IR-only frozen-model predictions; never opens fresh raw references or support masks."""
import os,sys,json,time,hashlib,argparse
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');sys.dont_write_bytecode=True
import numpy as np,torch
from torch.nn import functional as F
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OLD=ROOT/'research/final_round_20261112/execution';INPUT=HERE/'confirmation_inputs'
sys.path.insert(0,str(OLD));from shared_model import SharedGprof,rotate_geometry
torch.set_num_threads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@torch.no_grad()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--epoch',type=int,required=True);args=ap.parse_args();out=HERE/'confirmation_predictions'/args.config/f'seed{args.seed}';out.mkdir(parents=True,exist_ok=True);dest=out/f'PRED_epoch{args.epoch}.npz';receipt=dest.with_suffix('.json')
 ready=json.loads((INPUT/'READY.json').read_text());assert ready['status']=='COMPLETE_IR_ONLY_NO_NEW_REFERENCE_READ';assert ready['target_labels_or_masks_read'] is False
 modelpath=HERE/'checkpoints'/f'B0_seed{args.seed}_epoch160.pt' if args.config=='B0' else HERE/'models'/args.config/f'seed{args.seed}'/f'MODEL_epoch{args.epoch}.pt'
 if receipt.exists():
  old=json.loads(receipt.read_text());assert old['prediction_sha256']==sha(dest);assert old['checkpoint_sha256']==sha(modelpath);assert old['input_ready_sha256']==sha(INPUT/'READY.json');print('ALREADY_FROZEN_AND_VERIFIED',dest);return
 start=time.perf_counter();records=ready['records'];net=SharedGprof().cuda();net.load_state_dict(torch.load(modelpath,map_location='cpu',weights_only=False)['model']);net.eval();fine=[];full=[]
 for i in range(0,len(records),2):
  xs=[]
  for r in records[i:i+2]:
   path=INPUT/Path(r['file']).name;assert sha(path)==r['sha256']
   with np.load(path,allow_pickle=False) as z:
    assert set(z.files)=={'X','pass_id','storm'};assert str(z['pass_id'])==r['pass_id'];assert str(z['storm'])==r['storm'];xs.append(z['X'].astype(np.float32))
  x=torch.from_numpy(np.stack(xs)).cuda();psum=None
  for k in range(4):
   for flip in [False,True]:
    with torch.autocast('cuda',dtype=torch.bfloat16):p=net(rotate_geometry(x,k,flip),return_fine=True).softmax(1)
    if flip:p=p.flip(-1)
    p=torch.rot90(p,-k,(-2,-1));psum=p if psum is None else psum+p
  p=psum/8;fine.append(p.cpu().numpy());full.append(F.avg_pool2d(p,4).cpu().numpy())
 fine=np.concatenate(fine);full=np.concatenate(full);assert np.isfinite(fine).all();np.testing.assert_allclose(fine.sum(1),1,atol=2e-6);np.testing.assert_allclose(full.sum(1),1,atol=2e-6)
 np.savez_compressed(dest,fine_prob=fine,full_prob=full,pass_id=np.array([r['pass_id'] for r in records]),storm=np.array([r['storm'] for r in records]),class_order=np.array([0,1,2,4]))
 result=dict(status='COMPLETE_BLIND_IR_ONLY_PREDICTION',config=args.config,seed=args.seed,epoch=args.epoch,passes=len(records),storms=len({r['storm'] for r in records}),checkpoint_sha256=sha(modelpath),input_ready_sha256=sha(INPUT/'READY.json'),prediction_sha256=sha(dest),predictor_sha256=sha(Path(__file__)),seconds=time.perf_counter()-start,D4_transforms=8,new_reference_or_support_read=False,only_inference_input='22channel IR/geometry X')
 receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()

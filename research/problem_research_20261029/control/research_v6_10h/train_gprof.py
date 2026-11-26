"""Same-observation four-fraction adaptation of the official GPROF-IR backbone."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import time,json,argparse
import numpy as np
import torch
from torch import nn
import train_multiscale as base
from gprof_backbone import GprofComposition
old=base.old;HERE=Path(__file__).resolve().parent

def train(s,tr,a,epochs,seed,callback):
 rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 net=GprofComposition(s['X'].shape[1]).cuda();counts={str(st):sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])}
 w=np.array([1/counts[str(s['storm'][i])] for i in tr],np.float32);w/=w.mean();wm=dict(zip(tr,w))
 prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=w)
 with torch.no_grad():net.head[-1].bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
 opt=torch.optim.AdamW(net.parameters(),lr=getattr(a,'lr',.001),weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00003)
 if '_Xgpu' not in s:s['_Xgpu']=torch.tensor(s['X'],device='cuda')
 start=time.monotonic()
 for ep in range(1,epochs+1):
  net.train();order=rng.permutation(tr);losses=[]
  for j in range(0,len(order),a.batch):
   ids=order[j:j+a.batch];x,y,m=old.batch(s,ids,rng);ww=torch.tensor([wm[i] for i in ids],device='cuda')
   stable=bool(getattr(a,'stable_mixture_ce',0))
   with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x,return_log_probs=True) if stable else net(x)
   if stable:
    assert a.loss=='ce';parts=(-(y*p).sum(1)*m).sum((1,2))/m.sum((1,2)).clamp_min(1)
   else:parts=base.loss_parts(p,y,m,a.loss)
   loss=(parts*ww).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
  sched.step()
  if ep in a.checkpoints or ep==epochs:old.core.GATE.check();callback(net,ep)
  if ep%10==0:print(json.dumps(dict(epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start,1))),flush=True)
 return net

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',default='wv_time');ap.add_argument('--loss',choices=['ce','mse'],default='ce');ap.add_argument('--lr',type=float,default=.001);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=2);ap.add_argument('--seed',type=int,default=base.SEED);a=ap.parse_args()
 name=f'{a.mode}_{a.loss}_s{a.seed}'+(f'_lr{a.lr:g}' if a.lr!=.001 else '');out=HERE/'gprof_v1'/name;out.mkdir(parents=True,exist_ok=True)
 plan=dict(**{k:v for k,v in vars(a).items() if k!='lr' or v!=.001},architecture='Official GPROF-IR small EncoderDecoder config via unchanged pytorch_retrieve 0.1.6 convolution modules',adaptations='Input 20 fixed normalized IR/time/validity/xy channels; original quantile head replaced with four composition probabilities and 4x4 area averaging to 16 km; fixed storm-separated training schedule',not_claimed='Exact original task/weights/score replication',input='Same four-band three-frame sources as all v6 models',selection='development G then MSE',retrospective_access=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 s,d=old.scenes(a.mode);scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
 for fold in range(5):
  tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fpath=out/f'OOF_fold{fold}.npz'
  if fpath.exists():
   with np.load(fpath) as z:
    for ep in scores:scores[ep][take]=z[ep]
   continue
  def cb(net,ep):
   p=old.to_rows(s,va,old.predict(net,s,va));scores[str(ep)][take]=p[take]
   torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold,input_channels=s['X'].shape[1]),out/f'epoch{ep}_fold{fold}.pt')
  net=train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache()
  np.savez_compressed(fpath,**{ep:p[take] for ep,p in scores.items()},tie=d['tie'][take]);print('FOLD_COMPLETE',name,fold,flush=True)
 results=[dict(epoch=int(ep),**old.metrics(d,p)) for ep,p in scores.items()];best=min(results,key=lambda q:(q['macro']['radial_G'],q['macro']['cell_MSE']))
 np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
 base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,parameters=sum(p.numel() for p in GprofComposition(s['X'].shape[1]).parameters()),wall_seconds=time.monotonic()-start,retrospective_access=False))
 print(json.dumps(dict(model=name,epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

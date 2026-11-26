"""Test whether real vertical precipitation supervision resolves IR rain-type ambiguity.

Standard multitask heads are a baseline. The profile bottleneck constrains the
composition head to predicted vertical rate/occupancy summaries, with no direct
high-dimensional bypass. No claim that multitask learning itself is new.
"""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json,argparse,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_multiscale as base
old=base.old;HERE=Path(__file__).resolve().parent

class ProfileNet(base.ContextNet):
 def __init__(self,cin,width=64,kind='aux',naux=28):
  super().__init__(cin,width,True,False)
  self.kind=kind;self.naux=naux
  self.profile=nn.Sequential(nn.Conv2d(width,width,1),nn.SiLU(),nn.Conv2d(width,naux,1))
  if kind=='bottleneck':self.head=nn.Sequential(nn.Conv2d(naux,64,1),nn.SiLU(),nn.Conv2d(64,4,1))
  if kind=='conditioned':self.head=nn.Sequential(nn.Conv2d(width+naux,64,1),nn.SiLU(),nn.Conv2d(64,4,1))
 def forward(self,x,return_aux=False):
  x=self.local(self.stem(x));skips=[x]
  for block in self.down:x=block(x);skips.append(x)
  shape=x.shape;seq=x.flatten(2).transpose(1,2);q=self.ln(seq)
  seq=seq+self.attn(q,q,q,need_weights=False)[0];x=seq.transpose(1,2).reshape(shape)
  for block,skip in zip(self.up,reversed(skips[:-1])):x=block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
  z=self.profile(x).float()
  aux=torch.cat([F.softplus(z[:,:7]),z[:,7:].sigmoid()],1) if self.naux>7 else F.softplus(z)
  inp=aux if self.kind=='bottleneck' else torch.cat([x,aux.to(x.dtype)],1) if self.kind=='conditioned' else x
  p=self.head(inp).float().softmax(1)
  return (p,aux) if return_aux else p

def train(s,tr,a,epochs,seed,callback):
 rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 net=ProfileNet(s['X'].shape[1],a.width,a.kind,a.naux).cuda()
 count={str(st):sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])}
 w=np.array([1/count[str(s['storm'][i])] for i in tr],np.float32);w/=w.mean();wm=dict(zip(tr,w))
 prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=w)
 head=net.head if a.kind=='aux' else net.head[-1]
 with torch.no_grad():head.bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00003)
 x=torch.tensor(s['X'],device='cuda').float();y=torch.tensor(s['Y'],device='cuda');m=torch.tensor(s['M'],device='cuda')
 aux=torch.tensor(s['A'],device='cuda');am=torch.tensor(s['AM'],device='cuda')
 if a.shuffle==1:
  # Auxiliary association is broken only within the outer training fold.
  permutation=rng.permutation(tr);aux[tr]=aux[permutation].clone();am[tr]=am[permutation].clone()
 elif a.shuffle==2:
  # Stronger matched-support null: keep every mask and per-target marginal;
  # break auxiliary/input association only among valid training-fold cells.
  srng=np.random.default_rng(seed+9000);values=aux[tr].clone();masks=am[tr]
  for k in range(a.naux):
   flat=values[:,k].reshape(-1).clone();indices=torch.nonzero(masks[:,k].reshape(-1)>0,as_tuple=True)[0]
   perm=torch.tensor(srng.permutation(len(indices)),device='cuda');flat[indices]=flat[indices[perm]].clone();values[:,k]=flat.reshape(values[:,k].shape)
  aux[tr]=values
 start=time.monotonic()
 for ep in range(1,epochs+1):
  net.train();order=rng.permutation(tr);losses=[]
  for j in range(0,len(order),a.batch):
   ids=order[j:j+a.batch];v=[x[ids],y[ids],m[ids],aux[ids],am[ids]];k=int(rng.integers(4))
   flip=bool(rng.integers(2))
   if getattr(a,'geometry',0):
    from train_parallax import rotate
    xx=rotate(v[0],k,flip,False);v=[torch.rot90(q,k,(-2,-1)) for q in v[1:]]
    if flip:v=[q.flip(-1) for q in v]
    v=[xx,*v]
   else:
    v=[torch.rot90(q,k,(-2,-1)) for q in v]
    if flip:v=[q.flip(-1) for q in v]
   xx,yy,mm,aa,ma=v;ww=torch.tensor([wm[i] for i in ids],device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):p,ap=net(xx,True)
   main=base.loss_parts(p,yy,mm,a.loss)
   # Per-target normalization prevents the shallower layer's missing values
   # from changing task weight. Missing profile bins contribute no loss.
   ad=((ap-aa).square()*ma).sum((2,3))/ma.sum((2,3)).clamp_min(1)
   known=ma.sum((2,3))>0;al=(ad*known).sum(1)/known.sum(1).clamp_min(1)
   loss=((main+a.aux_weight*al)*ww).mean()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
  sched.step()
  if ep in a.checkpoints or ep==epochs:old.core.GATE.check();callback(net,ep,x)
  if ep%40==0:print(json.dumps(dict(epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start,1))),flush=True)
 return net

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',default='wv_time');ap.add_argument('--kind',choices=['aux','bottleneck','conditioned'],default='aux');ap.add_argument('--naux',type=int,choices=[7,28],default=28);ap.add_argument('--aux-weight',type=float,default=1);ap.add_argument('--loss',choices=['ce','mse','multiscale'],default='ce');ap.add_argument('--shuffle',type=int,default=0);ap.add_argument('--target-set',choices=['standard','surface_repeat','vertical_only'],default='standard');ap.add_argument('--width',type=int,default=64);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--seed',type=int,default=base.SEED);a=ap.parse_args()
 name=f'{a.mode}_{a.kind}{a.naux}_L{a.aux_weight:g}_{a.loss}_shuffle{a.shuffle}_w{a.width}_s{a.seed}'
 if a.target_set!='standard':name+='_'+a.target_set
 out=HERE/'profile_v1'/name;out.mkdir(parents=True,exist_ok=True);old.core.GATE.check()
 plan_args={k:v for k,v in vars(a).items() if k!='target_set' or v!='standard'}
 plan=dict(**plan_args,input='Fixed v5 infrared only',auxiliary_supervision='Real fixed matched KuGMI vertical rates and occupancy, development only',selection='development G then MSE',folds='original40storm5fold',retrospective_access=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 s,d=base.data(a.mode)
 with np.load(HERE/'profile_targets_v1'/('DEV.npz' if a.naux==7 else 'DEV_OCCUPANCY.npz')) as z:
  np.testing.assert_array_equal(z['pass_id'],s['pass_id']);s['A']=z['targets'].copy();s['AM']=z['valid'].astype(np.float32)
 if a.target_set=='surface_repeat':
  assert a.naux==7
  s['A']=np.repeat(s['A'][:,:1],7,axis=1)
  # Keep the original seven profile masks, so capacity and known support match.
 elif a.target_set=='vertical_only':
  assert a.naux==7
  # Retain exactly the same head and dimensions; the surface task is masked out.
  s['AM'][:,0]=0
 # Auxiliary support cannot create supervision outside the original reference.
 assert (s['AM']<=s['M'][:,None]).all()
 scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};aux_scores={str(ep):np.full((len(s['X']),a.naux,65,65),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
 for fold in range(5):
  tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fpath=out/f'OOF_fold{fold}.npz'
  if fpath.exists():
   with np.load(fpath) as z:
    for ep in scores:scores[ep][take]=z[ep];aux_scores[ep][va]=z['aux_'+ep]
   continue
  def cb(net,ep,x):
   p=old.to_rows(s,va,base.predict(net,x,va));scores[str(ep)][take]=p[take]
   net.eval()
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    for j in range(0,len(va),8):
     ids=va[j:j+8];aux_scores[str(ep)][ids]=net(x[ids],True)[1].cpu().numpy()
   torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold,input_channels=s['X'].shape[1]),out/f'epoch{ep}_fold{fold}.pt')
  net=train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache()
  np.savez_compressed(fpath,**{ep:p[take] for ep,p in scores.items()},**{'aux_'+ep:p[va] for ep,p in aux_scores.items()},tie=d['tie'][take])
  print('FOLD_COMPLETE',name,fold,flush=True)
 results=[dict(epoch=int(ep),**old.metrics(d,p)) for ep,p in scores.items()]
 best=min(results,key=lambda q:(q['macro']['radial_G'],q['macro']['cell_MSE']))
 np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
 ep=str(best['epoch']);np.savez_compressed(out/'AUX_OOF.npz',pred=aux_scores[ep],pass_id=s['pass_id'])
 ae=((aux_scores[ep]-s['A'])**2*s['AM']).sum((0,2,3))/s['AM'].sum((0,2,3)).clip(1)
 base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,auxiliary_MSE_per_target=ae.tolist(),parameters=sum(p.numel() for p in ProfileNet(s['X'].shape[1],a.width,a.kind,a.naux).parameters()),wall_seconds=time.monotonic()-start,retrospective_access=False))
 print(json.dumps(dict(model=name,selected_epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

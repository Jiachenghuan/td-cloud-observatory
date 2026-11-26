"""Profile-defined rain subtypes as a structured refinement of four-type supervision."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_multiscale as base
old=base.old;HERE=Path(__file__).resolve().parent
K=[1,4,4,2];OFF=np.cumsum([0]+K)

class SubtypeNet(base.ContextNet):
 def __init__(self,cin,width=64):
  super().__init__(cin,width,True,False);self.head=nn.Conv2d(width,sum(K),1)
 def forward(self,x,return_sub=False):
  x=self.local(self.stem(x));skips=[x]
  for block in self.down:x=block(x);skips.append(x)
  shape=x.shape;seq=x.flatten(2).transpose(1,2);q=self.ln(seq);seq=seq+self.attn(q,q,q,need_weights=False)[0];x=seq.transpose(1,2).reshape(shape)
  for block,skip in zip(self.up,reversed(skips[:-1])):x=block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
  sub=self.head(x).float().softmax(1);p=torch.stack([sub[:,OFF[c]:OFF[c+1]].sum(1) for c in range(4)],1)
  return (p,sub) if return_sub else p

def train(s,tr,a,epochs,seed,callback):
 rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);net=SubtypeNet(s['X'].shape[1]).cuda()
 count={str(st):sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])};w=np.array([1/count[str(s['storm'][i])] for i in tr],np.float32);w/=w.mean();wm=dict(zip(tr,w))
 prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=w)
 bias=np.concatenate([np.full(k,np.log(max(prior[c]/k,1e-7))) for c,k in enumerate(K)])
 with torch.no_grad():net.head.bias.copy_(torch.tensor(bias,device='cuda'))
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00003)
 x=torch.tensor(s['X'],device='cuda').float();y=torch.tensor(s['Y'],device='cuda');m=torch.tensor(s['M'],device='cuda');sy=torch.tensor(s['YS'],device='cuda');sm=torch.tensor(s['SM'],device='cuda');start=time.monotonic()
 for ep in range(1,epochs+1):
  net.train();order=rng.permutation(tr);losses=[]
  for j in range(0,len(order),a.batch):
   ids=order[j:j+a.batch];v=[x[ids],y[ids],m[ids],sy[ids],sm[ids]];k=int(rng.integers(4));v=[torch.rot90(q,k,(-2,-1)) for q in v]
   if rng.integers(2):v=[q.flip(-1) for q in v]
   xx,yy,mm,ss,ms=v;ww=torch.tensor([wm[i] for i in ids],device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):p,sub=net(xx,True)
   parent=torch.cat([p[:,c:c+1].expand(-1,k,-1,-1) for c,k in enumerate(K)],1)
   conditional=-(ss*(sub.clamp_min(1e-7).log()-parent.clamp_min(1e-7).log())).sum(1)
   aux=(conditional*ms).sum((1,2))/ms.sum((1,2)).clamp_min(1)
   loss=((base.loss_parts(p,yy,mm,'ce')+a.subtype_weight*aux)*ww).mean()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
  sched.step()
  if ep in a.checkpoints or ep==epochs:old.core.GATE.check();callback(net,ep,x)
  if ep%40==0:print(json.dumps(dict(epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start,1))),flush=True)
 return net

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['profile7','surface1','random'],default='profile7');ap.add_argument('--mode',default='wv_time');ap.add_argument('--subtype-weight',type=float,default=1);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--seed',type=int,default=base.SEED);a=ap.parse_args()
 name=f'{a.mode}_{a.kind}_L{a.subtype_weight:g}_s{a.seed}';out=HERE/'subtypes_v1'/name;out.mkdir(parents=True,exist_ok=True)
 plan=dict(**vars(a),subtypes=K,head='11 softmax profile-subtype probabilities exactly aggregated into original four classes',loss='Original four-class soft CE plus conditional within-class subtype CE only on valid profile support',clusters='Each outer fold uses only its training storms to fit subtype definitions',control='Same capacity and loss; surface-only physical intensity clusters or random native-footprint labels',retrospective_access=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 s,d=base.data(a.mode);scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
 for fold in range(5):
  tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fpath=out/f'OOF_fold{fold}.npz'
  if fpath.exists():
   with np.load(fpath) as z:
    for ep in scores:scores[ep][take]=z[ep]
   continue
  with np.load(HERE/'subtype_targets_v1'/f'{a.kind}_fold{fold}.npz') as z:
   np.testing.assert_array_equal(z['tie'],d['tie']);np.testing.assert_array_equal(z['fold'],d['fold']);ys=z['Ysub'].copy();ms=z['valid'].copy()
  s['YS']=np.zeros((len(s['X']),sum(K),4225),np.float32);s['SM']=np.zeros((len(s['X']),4225),np.float32)
  for i in range(len(s['X'])):
   ix=np.flatnonzero(s['row_scene']==i);s['YS'][i][:,s['row_cell'][ix]]=ys[ix].T;s['SM'][i,s['row_cell'][ix]]=ms[ix]
  s['YS']=s['YS'].reshape(-1,sum(K),65,65);s['SM']=s['SM'].reshape(-1,65,65);assert (s['SM']<=s['M']).all()
  def cb(net,ep,x):
   p=old.to_rows(s,va,base.predict(net,x,va));scores[str(ep)][take]=p[take];torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold,input_channels=s['X'].shape[1]),out/f'epoch{ep}_fold{fold}.pt')
  net=train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache()
  np.savez_compressed(fpath,**{ep:p[take] for ep,p in scores.items()},tie=d['tie'][take]);print('FOLD_COMPLETE',name,fold,flush=True)
 results=[dict(epoch=int(ep),**old.metrics(d,p)) for ep,p in scores.items()];best=min(results,key=lambda q:(q['macro']['radial_G'],q['macro']['cell_MSE']))
 np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
 base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,parameters=sum(p.numel() for p in SubtypeNet(s['X'].shape[1]).parameters()),wall_seconds=time.monotonic()-start,retrospective_access=False))
 print(json.dumps(dict(model=name,epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

"""Geometry-constrained alignment plus matched vertical-profile supervision.

All variants have the same data/support, context/auxiliary model and optimization.
None/fixed/lapse controls can be pooled ahead of training; learned and free-flow
variants differentiate through resampling. Effective height is not asserted to
be a validated cloud-top-height retrieval.
"""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_multiscale as base
from train_profile import ProfileNet
HERE=Path(__file__).resolve().parent;old=base.old
GROUPS=[[0,1,2,3,12,15],[4,5,6,7,13,16],[8,9,10,11,14,17]]

def pool(x):
 x=x[:,:,:520,:520];mean=F.avg_pool2d(x,8);std=(F.avg_pool2d(x*x,8)-mean*mean).clamp_min(1e-6).sqrt()
 return torch.cat([mean,std,-F.max_pool2d(-x,8),F.max_pool2d(x,8)],1)

def warp(x,g,heights=None,flows=None):
 x=x[:,:,:520,:520];g=g[:,:,:520,:520]
 yy,xx=torch.meshgrid(torch.arange(520,device=x.device,dtype=torch.float32),torch.arange(520,device=x.device,dtype=torch.float32),indexing='ij')
 coords=torch.stack([xx,yy],-1)[None];out=x.clone()
 for t,channels in enumerate(GROUPS):
  flow=g*heights[:,t:t+1] if flows is None else flows[:,t]
  grid=(coords+flow.permute(0,2,3,1))*2/519-1
  out[:,channels]=F.grid_sample(x[:,channels],grid,mode='bilinear',padding_mode='zeros',align_corners=True)
 return out

def rotate(x,k,flip,raw):
 size=520 if raw else 65;x=x[:,:,:size,:size];x=torch.rot90(x,k,(-2,-1)).clone()
 gx,gy=x[:,-2].clone(),x[:,-1].clone()
 if k==1:x[:,-2],x[:,-1]=gy,-gx
 elif k==2:x[:,-2],x[:,-1]=-gx,-gy
 elif k==3:x[:,-2],x[:,-1]=-gy,gx
 if flip:x=x.flip(-1);x[:,-2]=-x[:,-2]
 return x

def free_flow(z,geo):
 # Same pointwise displacement-norm ceiling as the18km geometric-height model.
 flow=F.avg_pool2d(2*z.tanh(),5,stride=1,padding=2,count_include_pad=False)
 flow=F.interpolate(flow,size=(520,520),mode='bilinear',align_corners=False).reshape(len(z),3,2,520,520)
 # Match the learned-height head's9km initial displacement, while retaining
 # access to every direction inside the same norm ball after optimization.
 magnitude=torch.linalg.vector_norm(geo,dim=1,keepdim=True)
 flow=flow+.5*(geo/magnitude.clamp_min(1e-8))[:,None]
 flow=flow/torch.linalg.vector_norm(flow,dim=2,keepdim=True).clamp_min(1)
 return flow*(18*magnitude)[:,None]

def load_data(kind):
 s,d=old.scenes('wv_time')
 with np.load(HERE/'parallax_geometry_v1/DEV.npz') as z:
  np.testing.assert_array_equal(z['pass_id'],s['pass_id']);g=z['displacement_pixels_per_km'].copy()
 if kind in ['learned','free']:
  s['X']=np.concatenate([s['X'],np.pad(g,((0,0),(0,0),(0,8),(0,8))).astype(np.float16)],1)
 else:
  cache=HERE/'parallax_geometry_v1'/f'features_{kind}.npz'
  if cache.exists():
   with np.load(cache) as z:np.testing.assert_array_equal(z['pass_id'],s['pass_id']);s['X']=z['X'].copy()
  else:
   features=[]
   with torch.no_grad():
    for i in range(len(g)):
     x=torch.tensor(s['X'][i:i+1].astype(np.float32));geo=torch.tensor(g[i:i+1]);x=x[:,:,:520,:520]
     if kind=='fixed10':h=torch.full((1,3,520,520),10.)
     elif kind=='lapse':h=((300-(x[:,[0,4,8]]*30+235))/6.5).clamp(0,18)
     if kind!='none':x=warp(x,geo,h)
     features.append(torch.cat([pool(x),F.avg_pool2d(geo,8)],1).numpy()[0].astype(np.float16))
   s['X']=np.stack(features);old.core.GATE.check();np.savez_compressed(cache,X=s['X'],pass_id=s['pass_id'])
 with np.load(HERE/'profile_targets_v1/DEV.npz') as z:
  np.testing.assert_array_equal(z['pass_id'],s['pass_id']);s['A']=z['targets'].copy();s['AM']=z['valid'].astype(np.float32)
 assert (s['AM']<=s['M'][:,None]).all()
 return s,d

class ParallaxNet(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  self.retrieval=ProfileNet(82,64,'aux',7)
  self.height=nn.Sequential(nn.Conv2d(82,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,6,1))
  nn.init.zeros_(self.height[-1].weight);nn.init.zeros_(self.height[-1].bias)
 @property
 def head(self):return self.retrieval.head
 def forward(self,x,return_aux=False):
  if self.kind in ['learned','free']:
   raw=x[:,:20,:520,:520];geo=x[:,20:22,:520,:520];geom=F.avg_pool2d(geo,8)
   z=self.height(torch.cat([pool(raw),geom],1)).float()
   if self.kind=='learned':
    h=18*z[:,:3].sigmoid();h=F.avg_pool2d(h,5,stride=1,padding=2,count_include_pad=False);h=F.interpolate(h,size=(520,520),mode='bilinear',align_corners=False);corrected=warp(raw,geo,h)
   else:
    corrected=warp(raw,geo,flows=free_flow(z,geo))
   x=torch.cat([pool(corrected),geom],1)
  return self.retrieval(x,return_aux)

def train(s,tr,a,epochs,seed,callback):
 rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);net=ParallaxNet(a.kind).cuda()
 count={str(st):sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])};w=np.array([1/count[str(s['storm'][i])] for i in tr],np.float32);w/=w.mean();wm=dict(zip(tr,w))
 prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=w)
 with torch.no_grad():net.head.bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00003)
 x=torch.tensor(s['X'],device='cuda');y=torch.tensor(s['Y'],device='cuda');m=torch.tensor(s['M'],device='cuda');aux=torch.tensor(s['A'],device='cuda');am=torch.tensor(s['AM'],device='cuda');start=time.monotonic()
 for ep in range(1,epochs+1):
  net.train();order=rng.permutation(tr);losses=[]
  for j in range(0,len(order),a.batch):
   ids=order[j:j+a.batch];k=int(rng.integers(4));flip=bool(rng.integers(2));xx=rotate(x[ids].float(),k,flip,a.kind in ['learned','free'])
   v=[torch.rot90(q,k,(-2,-1)) for q in [y[ids],m[ids],aux[ids],am[ids]]]
   if flip:v=[q.flip(-1) for q in v]
   yy,mm,aa,ma=v;ww=torch.tensor([wm[i] for i in ids],device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):p,pa=net(xx,True)
   ad=((pa-aa).square()*ma).sum((2,3))/ma.sum((2,3)).clamp_min(1);known=ma.sum((2,3))>0;al=(ad*known).sum(1)/known.sum(1).clamp_min(1)
   loss=((base.loss_parts(p,yy,mm,'ce')+a.aux_weight*al)*ww).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
  sched.step()
  if ep in a.checkpoints or ep==epochs:old.core.GATE.check();callback(net,ep,x)
  if ep%20==0:print(json.dumps(dict(epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start,1))),flush=True)
 return net

def predict(net,x,ids):
 net.eval();pp=[]
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  for j in range(0,len(ids),4):pp.append(net(x[ids[j:j+4]].float()).cpu().numpy())
 return np.concatenate(pp)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['none','fixed10','lapse','learned','free'],default='none');ap.add_argument('--aux-weight',type=float,default=1);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--seed',type=int,default=base.SEED);a=ap.parse_args()
 name=f'{a.kind}_aux{a.aux_weight:g}_s{a.seed}';out=HERE/'parallax_v1'/name;out.mkdir(parents=True,exist_ok=True)
 plan=dict(**vars(a),input='Same four-band three-frame observations plus deterministic HSD view geometry from already available location metadata',geometry='Exact ellipsoid ray direction approximated linearly on 0-18km, verified <.1 fine pixel midpoint error',height='fixed10=10km; lapse=clip((300-T13)/6.5,0,18); learned=bounded effective sampling height per frame; free=two-axis flow with pointwise norm capped at the same18km-height geometric displacement',augmentation='D4 rotates image maps AND displacement-vector components',comparison='All five share context/auxiliary architecture, seven original profile targets, optimizer and batch size. Geometry-only control identifies added-location benefit.',selection='development G then MSE',interpretation='Effective learned height is a registration parameter, not validated physical cloud top height',retrospective_access=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 s,d=load_data(a.kind);scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
 for fold in range(5):
  tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fpath=out/f'OOF_fold{fold}.npz'
  if fpath.exists():
   with np.load(fpath) as z:
    for ep in scores:scores[ep][take]=z[ep]
   continue
  def cb(net,ep,x):
   p=old.to_rows(s,va,predict(net,x,va));scores[str(ep)][take]=p[take];torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold,input_channels=s['X'].shape[1]),out/f'epoch{ep}_fold{fold}.pt')
  net=train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache()
  np.savez_compressed(fpath,**{ep:p[take] for ep,p in scores.items()},tie=d['tie'][take]);print('FOLD_COMPLETE',name,fold,flush=True)
 results=[dict(epoch=int(ep),**old.metrics(d,p)) for ep,p in scores.items()];best=min(results,key=lambda q:(q['macro']['radial_G'],q['macro']['cell_MSE']))
 np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
 base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,parameters=sum(p.numel() for p in ParallaxNet(a.kind).parameters()),wall_seconds=time.monotonic()-start,retrospective_access=False))
 print(json.dumps(dict(model=name,epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

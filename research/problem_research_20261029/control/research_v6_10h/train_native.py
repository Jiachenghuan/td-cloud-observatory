"""Retain observed footprint locations during learning instead of only cell means."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,time,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import train_multiscale as base
from train_measure import MeasureNet
from gprof_backbone import GprofComposition
HERE=Path(__file__).resolve().parent;old=base.old

class NativeMeasure(MeasureNet):
 def __init__(self,cin,aux=False):
  super().__init__(cin,'mixture',False);self.aux=aux
  if aux:self.profile=nn.Sequential(nn.Conv2d(64,64,1),nn.SiLU(),nn.Conv2d(64,7,1))
 def forward(self,x,details=False):
  x=x[:,:,:520,:520]
  if getattr(self,'differentiable_inputs',False):
   from train_parallax import pool
   stats=pool(x)
  else:stats=base.pool_inputs(x)
  point=self.point(x);distribution=torch.cat([F.avg_pool2d(point,8),F.max_pool2d(point,8)],1)
  net=self.context;y=net.local(net.stem(torch.cat([stats.to(distribution.dtype),distribution],1)));skips=[y]
  for block in net.down:y=block(y);skips.append(y)
  shape=y.shape;seq=y.flatten(2).transpose(1,2);q=net.ln(seq);seq=seq+net.attn(q,q,q,need_weights=False)[0];y=seq.transpose(1,2).reshape(shape)
  for block,skip in zip(net.up,reversed(skips[:-1])):y=block(torch.cat([F.interpolate(y,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
  z=self.head(y).float();fine=(self.point_head(point).float()+z.repeat_interleave(8,-2).repeat_interleave(8,-1)).softmax(1);p=F.avg_pool2d(fine,8)
  return (p,fine,F.softplus(self.profile(y).float()) if self.aux else None) if details else p

class NativeGprof(GprofComposition):
 def __init__(self,cin,aux=False):
  super().__init__(cin);self.aux=aux
  if aux:self.profile=nn.Sequential(nn.Conv2d(58,58,1),nn.SiLU(),nn.Conv2d(58,7,1))
 def forward(self,x,details=False):
  x=F.pad(x[:,:,:520,:520],(0,24,0,24));z=self.decoder(self.encoder(self.stem(x)));fine=self.head(z).float().softmax(1)[:,:,:260,:260];p=F.avg_pool2d(fine,4)
  if not details:return p
  aux=F.avg_pool2d(F.softplus(self.profile(z).float())[:,:,:260,:260],4) if self.aux else None
  return p,fine.repeat_interleave(2,-2).repeat_interleave(2,-1),aux

class NativeAligned(nn.Module):
 def __init__(self,backbone,alignment,aux=False,pointwise_control=False):
  super().__init__();self.alignment=alignment;self.retrieval=(NativeMeasure if backbone=='measure' else NativeGprof)(22,aux);self.retrieval.differentiable_inputs=True
  if backbone=='measure':
   # A5x5 effective receptive field (10km at2km sampling) resolves local cloud
   # cores/edges while the coarse branch supplies storm-scale context.
   # Every cell of the alignment x supervision factorial uses this same stem.
   self.retrieval.point=(nn.Sequential(nn.Conv2d(22,288,1),nn.SiLU(),nn.Conv2d(288,32,1),nn.SiLU()) if pointwise_control else nn.Sequential(nn.Conv2d(22,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU()))
  self.height=nn.Sequential(nn.Conv2d(82,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,6,1))
  nn.init.zeros_(self.height[-1].weight);nn.init.zeros_(self.height[-1].bias)
 @property
 def head(self):return self.retrieval.head
 def forward(self,x,details=False):
  import train_parallax as par
  raw=x[:,:20,:520,:520];geo=x[:,20:22,:520,:520]
  if self.alignment=='fixed10':corrected=par.warp(raw,geo,torch.full((len(x),3,520,520),10.,device=x.device))
  elif self.alignment in ['learned','free','reversed']:
   z=self.height(torch.cat([par.pool(raw),F.avg_pool2d(geo,8)],1)).float()
   if self.alignment!='free':
    h=18*z[:,:3].sigmoid();h=F.avg_pool2d(h,5,stride=1,padding=2,count_include_pad=False);h=F.interpolate(h,size=(520,520),mode='bilinear',align_corners=False);corrected=par.warp(raw,-geo if self.alignment=='reversed' else geo,h)
   else:
    corrected=par.warp(raw,geo,flows=par.free_flow(z,geo))
  else:corrected=raw
  return self.retrieval(F.pad(torch.cat([corrected,geo],1),(0,8,0,8)),details)

def make(a):
 if getattr(a,'alignment','absent')!='absent':return NativeAligned(a.backbone,a.alignment,bool(a.profile),bool(getattr(a,'pointwise_control',0)))
 return (NativeMeasure if a.backbone=='measure' else NativeGprof)(22 if getattr(a,'geometry',0) else 20,bool(a.profile))

def train(s,tr,a,epochs,seed,callback):
 rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);net=make(a).cuda();cnt={str(st):sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])};w=np.array([1/cnt[str(s['storm'][i])] for i in tr],np.float32);w/=w.mean();wm=dict(zip(tr,w))
 prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=w)
 with torch.no_grad():net.head[-1].bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00003)
 if '_Xgpu' not in s:s['_Xgpu']=torch.tensor(s['X'],device='cuda')
 nc=torch.tensor(s['NC'],device='cuda');nw=torch.tensor(s['NW'],device='cuda');ay=torch.tensor(s['A'],device='cuda');am=torch.tensor(s['AM'],device='cuda');start=time.monotonic()
 for ep in range(1,epochs+1):
  net.train();order=rng.permutation(tr);losses=[]
  for j in range(0,len(order),a.batch):
   ids=order[j:j+a.batch];x=s['_Xgpu'][ids].float()[:,:,:520,:520];v=[x,torch.tensor(s['Y'][ids],device='cuda'),torch.tensor(s['M'][ids],device='cuda'),nc[ids],nw[ids],ay[ids],am[ids]];k=int(rng.integers(4));flip=bool(rng.integers(2))
   if getattr(a,'geometry',0):
    from train_parallax import rotate
    xx=rotate(v[0],k,flip,True);v=[torch.rot90(q,k,(-2,-1)) for q in v[1:]]
    if flip:v=[q.flip(-1) for q in v]
    v=[xx,*v]
   else:
    v=[torch.rot90(q,k,(-2,-1)) for q in v]
    if flip:v=[q.flip(-1) for q in v]
   xx,yy,mm,cc,ww,aa,ma=v;xx=F.pad(xx,(0,8,0,8));weight=torch.tensor([wm[i] for i in ids],device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):p,fine,aux=net(xx,True)
   ce=F.nll_loss(fine.clamp_min(1e-7).log(),cc.long(),ignore_index=255,reduction='none');native=(ce*ww).sum((1,2))/ww.sum((1,2)).clamp_min(1)
   loss=base.loss_parts(p,yy,mm,'ce')+a.native_weight*native
   if a.profile:
    ad=((aux-aa).square()*ma).sum((2,3))/ma.sum((2,3)).clamp_min(1);known=ma.sum((2,3))>0;loss=loss+(ad*known).sum(1)/known.sum(1).clamp_min(1)
   loss=(loss*weight).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
  sched.step()
  if ep in a.checkpoints or ep==epochs:old.core.GATE.check();callback(net,ep)
  if ep%20==0:print(json.dumps(dict(epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start,1))),flush=True)
 return net

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['measure','gprof'],default='measure');ap.add_argument('--native-weight',type=float,default=1);ap.add_argument('--profile',type=int,default=0);ap.add_argument('--shuffle',type=int,default=0);ap.add_argument('--alignment',choices=['absent','none','fixed10','learned','free','reversed'],default='absent');ap.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3,4]);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=2);ap.add_argument('--seed',type=int,default=base.SEED);a=ap.parse_args();a.geometry=int(a.alignment!='absent')
 name=f'{a.backbone}_native{a.native_weight:g}_profile{a.profile}_shuffle{a.shuffle}_s{a.seed}'+('_align'+a.alignment if a.alignment!='absent' else '');out=HERE/'native_v1'/name;out.mkdir(parents=True,exist_ok=True)
 plan=dict(**{k:v for k,v in vars(a).items() if k!='folds'},supervision='Same source KuGMI categorical labels retained at matched native footprint locations, plus original cell fractions; optional seven profile targets',native_weighting='Each distinct matched footprint sums to weight1 within pass; storm-equal training',control='Within16km cell joint label/weight spatial permutation preserves all original fractions and weighted class histograms',prediction='IR only; full-cell area average, no reference support in network',alignment_geometry='If enabled, all alignment controls share22channels including same HSD view geometry and same6output height/flow head; D4 rotates vector components. Effective height is not validated CTH.',resolution='No2km independent truth claim; primary evaluation remains original16km common support',fresh_external_labels_read=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 s,d=old.scenes('wv_time')
 if a.geometry:
  with np.load(HERE/'parallax_geometry_v1/DEV.npz') as z:np.testing.assert_array_equal(z['pass_id'],s['pass_id']);g=z['displacement_pixels_per_km'].copy()
  s['X']=np.concatenate([s['X'],np.pad(g,((0,0),(0,0),(0,8),(0,8))).astype(np.float16)],1)
 with np.load(HERE/'native_targets_v1/DEV.npz') as z:np.testing.assert_array_equal(z['pass_id'],s['pass_id']);s['NC']=z['shuffled_classes' if a.shuffle else 'classes'].copy();s['NW']=z['shuffled_weights' if a.shuffle else 'weights'].copy()
 with np.load(HERE/'profile_targets_v1/DEV.npz') as z:np.testing.assert_array_equal(z['pass_id'],s['pass_id']);s['A']=z['targets'].copy();s['AM']=z['valid'].astype(np.float32)
 with np.load(HERE/'profile_queries_v1/DEV.npz') as z:np.testing.assert_array_equal(z['tie'],d['tie']);queries={k:z[k].copy() for k in ['classes','native_id']}
 scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
 for fold in a.folds:
  tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fp=out/f'OOF_fold{fold}.npz'
  if fp.exists():
   with np.load(fp) as z:
    for key in scores:scores[key][take]=z[key]
   continue
  def cb(net,ep):
   pred=old.to_rows(s,va,old.predict(net,s,va));scores[str(ep)][take]=pred[take];torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold),out/f'epoch{ep}_fold{fold}.pt')
   from native_metrics import evaluate_model
   base.save(out/f'NATIVE_METRICS_e{ep}_fold{fold}.json',evaluate_model(net,s,va,queries))
  net=train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache();np.savez_compressed(fp,**{key:p[take] for key,p in scores.items()},tie=d['tie'][take]);print('NATIVE_FOLD_COMPLETE',name,fold,flush=True)
 if sorted(a.folds)!=list(range(5)):
  take=np.isin(d['fold'],a.folds);dd={k:v[take] for k,v in d.items()};results=[dict(epoch=int(key),**old.metrics(dd,p[take])) for key,p in scores.items()];best=min(results,key=lambda x:(x['macro']['radial_G'],x['macro']['cell_MSE']))
  base.save(out/'PILOT_RESULT.json',dict(status='EXPLORATORY_SUBSET_FOLDS_ONLY',folds=a.folds,validation_storms=len(set(dd['storm'])),selected_epoch=best['epoch'],best_macro=best['macro'],results=results,wall_seconds=time.monotonic()-start,fresh_external_labels_read=False));print(json.dumps(dict(pilot=name,folds=a.folds,macro=best['macro'])),flush=True);return
 results=[dict(epoch=int(key),**old.metrics(d,p)) for key,p in scores.items()];best=min(results,key=lambda x:(x['macro']['radial_G'],x['macro']['cell_MSE']))
 np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie']);base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,parameters=sum(p.numel() for p in make(a).parameters()),wall_seconds=time.monotonic()-start,fresh_external_labels_read=False));print(json.dumps(dict(model=name,epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

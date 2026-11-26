"""Equal-capacity annular versus Cartesian context and cell versus joint loss."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,time,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import train_multiscale as base
HERE=Path(__file__).resolve().parent;old=base.old

def regions(kind):
 y,x=torch.meshgrid(torch.arange(65),torch.arange(65),indexing='ij');x=(x-32)*16.;y=(y-32)*16.;r=(x*x+y*y).sqrt();circle=(r<=500).float()
 if kind=='radial':
  centers=torch.linspace(0,500,16);w=(1-(r[None]-centers[:,None,None]).abs()/(500/15)).clamp_min(0)*circle
 else:
  centers=torch.linspace(-375,375,4);cy,cx=torch.meshgrid(centers,centers,indexing='ij');w=torch.exp(-((x[None]-cx.flatten()[:,None,None])**2+(y[None]-cy.flatten()[:,None,None])**2)/(2*150**2))*circle
 w=w/w.sum(0,keepdim=True).clamp_min(1e-8)
 return w

class RadialNet(base.ContextNet):
 def __init__(self,cin,kind='radial',width=64):
  super().__init__(cin,width,True,False);self.register_buffer('regions',regions(kind));self.position=nn.Parameter(torch.zeros(1,16,width));nn.init.normal_(self.position,std=.02)
  self.tokens=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,2*width,dropout=0.,activation='gelu',batch_first=True,norm_first=True),2,enable_nested_tensor=False)
  self.fuse=nn.Sequential(nn.Conv2d(width*2,width,1),base.Residual(width))
 def forward(self,x):
  x=self.local(self.stem(x));skips=[x]
  for block in self.down:x=block(x);skips.append(x)
  shape=x.shape;seq=x.flatten(2).transpose(1,2);q=self.ln(seq);seq=seq+self.attn(q,q,q,need_weights=False)[0];x=seq.transpose(1,2).reshape(shape)
  for block,skip in zip(self.up,reversed(skips[:-1])):x=block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
  weights=self.regions.to(x.dtype);token=torch.einsum('bchw,khw->bkc',x,weights)/weights.sum((1,2))[None,:,None].clamp_min(1)
  token=self.tokens(token+self.position);field=torch.einsum('bkc,khw->bchw',token,weights);x=self.fuse(torch.cat([x,field],1))
  return self.head(x).float().softmax(1)

def joint_loss(p,y,m,weight):
 local=base.loss_parts(p,y,m,'ce')
 if not weight:return local
 yy,xx=torch.meshgrid(torch.arange(65,device=p.device),torch.arange(65,device=p.device),indexing='ij');radius=((xx-32).square()+(yy-32).square()).sqrt()*16
 bins=torch.stack([(radius>=i*100)&((radius<(i+1)*100) if i<4 else (radius<=500)) for i in range(5)]).float();support=bins[None]*m[:,None];count=support.sum((2,3));valid=count>=10
 pred=torch.einsum('bchw,bkhw->bck',p,support)/count[:,None].clamp_min(1);target=torch.einsum('bchw,bkhw->bck',y,support)/count[:,None].clamp_min(1)
 ring_ce=-(target*pred.clamp_min(1e-7).log()).sum(1);ring_ce=(ring_ce*valid).sum(1)/valid.sum(1).clamp_min(1)
 return local+weight*ring_ce

def train(s,tr,a,epochs,seed,callback):
 rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);net=RadialNet(s['X'].shape[1],a.kind,a.width).cuda();cnt={str(st):sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])};w=np.array([1/cnt[str(s['storm'][i])] for i in tr],np.float32);w/=w.mean();wm=dict(zip(tr,w))
 prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=w)
 with torch.no_grad():net.head.bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00003)
 x=torch.tensor(s['X'],device='cuda').float();y=torch.tensor(s['Y'],device='cuda');m=torch.tensor(s['M'],device='cuda');start=time.monotonic()
 for ep in range(1,epochs+1):
  net.train();order=rng.permutation(tr);losses=[]
  for j in range(0,len(order),a.batch):
   ids=order[j:j+a.batch];xx,yy,mm=x[ids],y[ids],m[ids];k=int(rng.integers(4));flip=bool(rng.integers(2))
   if getattr(a,'geometry',0):
    from train_parallax import rotate
    xx=rotate(xx,k,flip,False);yy,mm=[torch.rot90(v,k,(-2,-1)) for v in [yy,mm]]
    if flip:yy,mm=[v.flip(-1) for v in [yy,mm]]
   else:
    xx,yy,mm=[torch.rot90(v,k,(-2,-1)) for v in [xx,yy,mm]]
    if flip:xx,yy,mm=[v.flip(-1) for v in [xx,yy,mm]]
   with torch.autocast('cuda',dtype=torch.bfloat16):p=net(xx)
   loss=(joint_loss(p,yy,mm,a.radial_weight)*torch.tensor([wm[i] for i in ids],device='cuda')).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
  sched.step()
  if ep in a.checkpoints or ep==epochs:old.core.GATE.check();callback(net,ep,x)
  if ep%20==0:print(json.dumps(dict(epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start,1))),flush=True)
 return net

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['radial','cartesian'],default='radial');ap.add_argument('--radial-weight',type=float,default=1);ap.add_argument('--width',type=int,default=64);ap.add_argument('--epochs',type=int,default=160);ap.add_argument('--checkpoints',type=int,nargs='+',default=[40,80,160]);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--seed',type=int,default=base.SEED);a=ap.parse_args()
 out=HERE/'radial_v1'/f'{a.kind}_R{a.radial_weight:g}_w{a.width}_s{a.seed}';out.mkdir(parents=True,exist_ok=True)
 plan=dict(**vars(a),hypothesis='Storm-centered radial context and scale-matched composition learning may help coherent rain-type organization beyond local pixel discrimination.',controls='2x2 radial versus Cartesian16tokens, cell CE versus cell+ring CE, exactly same trainable parameter count; existing ContextNet and GPROF remain stronger external comparators if scores favor them.',loss='Fourclass mean composition CE per observed100km ring with at least10cells, added to original cell CE. No reference mask input; pooling uses fixed geometric500km circle.',claim='Polar pooling and auxiliary scale losses are not new; scientific claim requires independent added value for type composition and radial shape beyond rain/no-rain.',fresh_external_labels_read=False)
 if (out/'PLAN.json').exists():assert json.loads((out/'PLAN.json').read_text())==plan
 else:base.save(out/'PLAN.json',plan)
 s,d=base.data('wv_time');scores={str(ep):np.full((len(d['Y']),4),np.nan,np.float32) for ep in a.checkpoints};start=time.monotonic()
 for fold in range(5):
  tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);take=d['fold']==fold;fp=out/f'OOF_fold{fold}.npz'
  if fp.exists():
   with np.load(fp) as z:
    np.testing.assert_array_equal(z['tie'],d['tie'][take])
    for key in scores:scores[key][take]=z[key]
   continue
  def cb(net,ep,x):
   pred=old.to_rows(s,va,base.predict(net,x,va));scores[str(ep)][take]=pred[take];torch.save(dict(model=net.state_dict(),args=vars(a),epoch=ep,fold=fold),out/f'epoch{ep}_fold{fold}.pt')
  net=train(s,tr,a,a.epochs,a.seed+fold,cb);del net;torch.cuda.empty_cache();np.savez_compressed(fp,**{key:p[take] for key,p in scores.items()},tie=d['tie'][take]);print('RADIAL_FOLD_COMPLETE',out.name,fold,flush=True)
 results=[dict(epoch=int(key),**old.metrics(d,p)) for key,p in scores.items()];best=min(results,key=lambda x:(x['macro']['radial_G'],x['macro']['cell_MSE']))
 np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie']);base.save(out/'RESULT.json',dict(status='COMPLETE_DEVELOPMENT',selected_epoch=best['epoch'],best_macro=best['macro'],results=results,parameters=sum(p.numel() for p in RadialNet(s['X'].shape[1],a.kind,a.width).parameters()),wall_seconds=time.monotonic()-start,fresh_external_labels_read=False));print(json.dumps(dict(model=out.name,epoch=best['epoch'],macro=best['macro'])),flush=True)

if __name__=='__main__':main()

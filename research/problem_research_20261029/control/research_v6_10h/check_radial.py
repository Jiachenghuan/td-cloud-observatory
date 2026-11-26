from pathlib import Path
import numpy as np,torch
import train_radial as r
torch.set_num_threads(2);torch.manual_seed(2026110625)
params={};checks={}
for kind in ['radial','cartesian']:
 net=r.RadialNet(80,kind);params[kind]=sum(p.numel() for p in net.parameters());p=net(torch.randn(1,80,65,65));assert torch.isfinite(p).all();torch.testing.assert_close(p.sum(1),torch.ones(1,65,65));loss=p[:,1].square().mean();loss.backward();assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
 w=net.regions;yy,xx=torch.meshgrid(torch.arange(65),torch.arange(65),indexing='ij');circle=((xx-32).square()+(yy-32).square()).sqrt()*16<=500;torch.testing.assert_close(w.sum(0)[circle],torch.ones_like(w.sum(0)[circle]));assert (w[:,~circle]==0).all();checks[kind]='finite forward/backward, simplex, normalized pooling within geometric circle'
assert len(set(params.values()))==1
p=torch.rand(2,4,65,65);p=p/p.sum(1,keepdim=True);y=torch.rand_like(p);y=y/y.sum(1,keepdim=True);m=(torch.rand(2,65,65)>.7).float()
got=r.joint_loss(p,y,m,1).numpy();expected=[];radius=np.hypot(*np.mgrid[-32:33,-32:33])*16
for i in range(2):
 pp=p[i].numpy();yy=y[i].numpy();mm=m[i].numpy().astype(bool);cell=-(yy[:,mm]*np.log(pp[:,mm])).sum(0).mean();ring=[]
 for j in range(5):
  take=mm&(radius>=100*j)&((radius<100*(j+1)) if j<4 else radius<=500)
  if take.sum()>=10:ring.append(-(yy[:,take].mean(1)*np.log(pp[:,take].mean(1))).sum())
 expected.append(cell+np.mean(ring))
np.testing.assert_allclose(got,expected,rtol=1e-6);assert (r.joint_loss(p,y,torch.zeros_like(m),1)==0).all()
r.base.save(r.HERE/'RADIAL_IMPLEMENTATION_CHECK.json',dict(status='PASS',parameters=params,checks=checks,joint_loss='Independent NumPy ring and cell calculation matches; no-support loss zero',fresh_external_labels_read=False));print(params,flush=True)

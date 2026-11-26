"""Inspect effective registration parameters on held-out development scenes."""
from pathlib import Path
import json,numpy as np,torch
from torch.nn import functional as F
import train_multiscale as b
import train_parallax as par
HERE=Path(__file__).resolve().parent

def main():
 torch.set_num_threads(2);s,d=b.old.scenes('wv_time')
 with np.load(HERE/'parallax_geometry_v1/DEV.npz') as z:g=z['displacement_pixels_per_km'].copy()
 features=[]
 with torch.no_grad():
  for i in range(len(g)):features.append(torch.cat([par.pool(torch.tensor(s['X'][i:i+1].astype(np.float32))),F.avg_pool2d(torch.tensor(g[i:i+1]),8)],1)[0])
 features=torch.stack(features);del s['X'];models={}
 paths=[HERE/'native_v1'/f'measure_native{n}_profile0_shuffle0_s2026110601_alignlearned' for n in [0,1]]+[HERE/'parallax_v1'/f'{kind}_aux1_s2026110601' for kind in ['learned','free']]
 for folder in paths:
  result=json.loads((folder/'RESULT.json').read_text());epoch=result['selected_epoch'];rows=[]
  for fold in range(5):
   ck=torch.load(folder/f'epoch{epoch}_fold{fold}.pt',map_location='cpu',weights_only=False);head=par.ParallaxNet('learned').height;head.load_state_dict({k.removeprefix('height.'):v for k,v in ck['model'].items() if k.startswith('height.')});head.eval()
   for i in np.flatnonzero(s['fold']==fold):
    with torch.no_grad():
     z=head(features[i:i+1]).float();geo=torch.tensor(g[i:i+1]);known=torch.tensor(s['M'][i]).bool();coarse_height=F.avg_pool2d(18*z[:,:3].sigmoid(),5,stride=1,padding=2,count_include_pad=False)
     if folder.name.startswith('free'):
      f=par.free_flow(z,geo);norm=torch.linalg.vector_norm(f,dim=2);maxnorm=18*torch.linalg.vector_norm(geo,dim=1);ratio=F.avg_pool2d(norm/maxnorm[:,None].clamp_min(1e-8),8)[0,:,known].numpy();values=ratio;unit='fraction of matched maximum displacement norm'
     else:values=coarse_height[0,:,known].numpy();unit='effective height km, not validated cloud top height'
    rows.append(dict(pass_id=str(s['pass_id'][i]),storm=str(s['storm'][i]),fold=fold,values_quantiles_per_time=np.quantile(values,[.05,.5,.95],axis=1).T.tolist(),mean_per_time=values.mean(1).tolist(),near_upper_bound_fraction=float((values>(.95 if folder.name.startswith('free') else 17.1)).mean()),unit=unit))
  models[folder.name]=dict(epoch=epoch,perpass=rows,mean_near_upper_bound_fraction=float(np.mean([v['near_upper_bound_fraction'] for v in rows])))
 b.save(HERE/'REGISTRATION_PARAMETER_DIAGNOSTICS.json',dict(status='COMPLETE_HELDOUT_DEVELOPMENT_PARAMETERS',models=models,interpretation='These parameters minimize retrieval loss; neither radar labels nor cloudtopheight validate them as physical cloud heights. Quantiles are within original eligible16km cells.',fresh_external_labels_read=False));print(json.dumps({k:v['mean_near_upper_bound_fraction'] for k,v in models.items()}),flush=True)

if __name__=='__main__':main()

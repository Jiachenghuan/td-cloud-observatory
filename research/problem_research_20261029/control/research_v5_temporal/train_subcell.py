"""Same U-Net and images, with observed within-cell class locations as supervision."""
import train_composition as t
import numpy as np,torch,json,time,argparse
from torch import nn
from torch.nn import functional as F
H=t.HERE;OUT=H/'subcell_neural_v1';STEPS=[30,60,120]

class FineUNet(t.CompositionUNet):
    def forward(self,x):
        skips=[]
        for i,b in enumerate(self.down):x=b(x if i==0 else F.max_pool2d(x,2));skips.append(x)
        for b,s in zip(self.up,reversed(skips[:-1])):x=b(torch.cat([F.interpolate(x,size=s.shape[-2:],mode='bilinear',align_corners=False),s],1))
        return self.head(x).float()[:,:,:520,:520]

def aggregate(prob,known):
    full=F.avg_pool2d(prob,8);count=F.avg_pool2d(known[:,None].float(),8)
    observed=F.avg_pool2d(prob*known[:,None],8)/count.clamp_min(1/64)
    return full,observed

def data(mode):
    s,d=t.scenes(mode)
    with np.load(H/'subcell_reference_v1/dev.npz') as z:
        lookup={str(p):i for i,p in enumerate(z['pass_id'])};s['L']=z['labels'][[lookup[str(p)] for p in s['pass_id']]]
    blocks=s['L'].reshape(-1,65,8,65,8).transpose(0,1,3,2,4).reshape(-1,65,65,64)
    counts=(blocks!=255).sum(3);hist=np.stack([np.divide((blocks==k).sum(3),counts,out=np.zeros_like(counts,dtype=float),where=counts>0) for k in range(4)],axis=1)
    np.testing.assert_allclose(hist,s['Y'],atol=1e-7,rtol=0);np.testing.assert_array_equal(counts>=52,s['M']>0)
    return s,d

def evaluate(net,s,ids):
    net.eval();full=[];obs=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for j in range(0,len(ids),2):
            ii=ids[j:j+2];p=net(s['_Xgpu'][ii].float()).softmax(1);a,b=aggregate(p,s['_Lgpu'][ii]!=255);full.append(a.cpu().numpy());obs.append(b.cpu().numpy())
    return t.to_rows(s,ids,np.concatenate(full)),t.to_rows(s,ids,np.concatenate(obs))

def run(mode,lam):
    t.core.GATE.check();s,d=data(mode);s['_Xgpu']=torch.tensor(s['X'],device='cuda');s['_Lgpu']=torch.tensor(s['L'],device='cuda');name=f'{mode}_R{lam:g}';out=OUT/name;out.mkdir(parents=True,exist_ok=True)
    t.core.save(out/'PLAN.json',dict(mode=mode,lambda_radial=lam,epochs=120,checkpoints=STEPS,width=16,seed=t.SEED,optimizer='same AdamW/cosine/augmentation as pooled-composition U-Net',loss='CE on existing known subcell class locations; first mean within each eligible16km cell then pass then storm; optional same radial loss',selection='old40 full64 G then cellMSE; observed-support is secondary',additional_information='same original reference; uses within-cell class arrangement discarded by proportion-only supervision, not new radar resolution',evaluation='report both uniform64-query aggregation and observed-reference-support aggregation; mask is an evaluation operator, never model input',test_access=False))
    scores={f'{kind}_{ep}':np.full((len(d['Y']),4),np.nan,np.float32) for kind in ['full','observed'] for ep in STEPS};start=time.monotonic()
    rings=torch.tensor(s['R'],device='cuda')
    for fold in range(5):
        tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold);mask=d['fold']==fold;ck=out/f'OOF_fold{fold}.npz'
        if ck.exists():
            with np.load(ck) as z:
                for k in scores:scores[k][mask]=z[k]
            continue
        rng=np.random.default_rng(t.SEED+fold);torch.manual_seed(t.SEED+fold);torch.cuda.manual_seed_all(t.SEED+fold);net=FineUNet(s['X'].shape[1],16).cuda()
        cnt={st:sum(s['storm'][tr]==st) for st in np.unique(s['storm'][tr])};ww=np.array([1/cnt[s['storm'][i]] for i in tr]);ww/=ww.mean();weights=dict(zip(tr,ww))
        prior=np.average(np.array([(s['Y'][i]*s['M'][i][None]).sum((1,2))/s['M'][i].sum() for i in tr]),axis=0,weights=ww)
        with torch.no_grad():net.head.bias.copy_(torch.tensor(np.log(np.clip(prior,1e-6,1)),device='cuda'))
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,120,eta_min=.00005);clock=time.monotonic()
        for ep in range(1,121):
            net.train();order=rng.permutation(tr);losses=[]
            for j in range(0,len(order),2):
                ids=order[j:j+2];x=s['_Xgpu'][ids].float();lab=s['_Lgpu'][ids];y=torch.tensor(s['Y'][ids],device='cuda');m=torch.tensor(s['M'][ids],device='cuda');w=torch.tensor([weights[i] for i in ids],device='cuda',dtype=torch.float32)
                k=int(rng.integers(4));flip=bool(rng.integers(2));x=torch.rot90(x[:,:,:520,:520],k,(-2,-1));lab=torch.rot90(lab,k,(-2,-1));y=torch.rot90(y,k,(-2,-1));m=torch.rot90(m,k,(-2,-1))
                if flip:x=x.flip(-1);lab=lab.flip(-1);y=y.flip(-1);m=m.flip(-1)
                x=F.pad(x,(0,8,0,8));known=lab!=255
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=net(x)
                px=F.cross_entropy(logits,lab.long(),ignore_index=255,reduction='none');cecell=F.avg_pool2d(px[:,None],8)[:,0]/F.avg_pool2d(known[:,None].float(),8)[:,0].clamp_min(1/64)
                ce=(cecell*m).sum((1,2))/m.sum((1,2))
                if lam:
                    _,p=aggregate(logits.softmax(1),known);rm=m[:,None]*rings[None];n=rm.sum((2,3));ok=n>=10;diff=torch.einsum('bkhw,brhw->brk',p-y,rm)/n.clamp_min(1)[:,:,None]
                    radial=(diff[:,:,[1,2]].abs().mean(2)*ok).sum(1)/ok.sum(1).clamp_min(1);loss=((ce+lam*radial)*w).mean()
                else:loss=(ce*w).mean()
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(loss.detach()))
            sched.step()
            if ep in STEPS:
                t.core.GATE.check();full,observed=evaluate(net,s,va);scores[f'full_{ep}'][mask]=full[mask];scores[f'observed_{ep}'][mask]=observed[mask]
                torch.save(dict(model=net.state_dict(),mode=mode,channels=s['X'].shape[1],epoch=ep,lambda_radial=lam,width=16),out/f'epoch{ep}_fold{fold}.pt')
            if ep%30==0:print(json.dumps(dict(name=name,fold=fold,epoch=ep,loss=float(np.mean(losses)),seconds=round(time.monotonic()-clock,1))),flush=True)
        np.savez_compressed(ck,**{k:v[mask] for k,v in scores.items()});del net;torch.cuda.empty_cache()
    results=[dict(aggregation=kind,epoch=ep,**t.metrics(d,scores[f'{kind}_{ep}'])) for kind in ['full','observed'] for ep in STEPS]
    best=min([r for r in results if r['aggregation']=='full'],key=lambda r:(r['macro']['radial_G'],r['macro']['cell_MSE']))
    np.savez_compressed(out/'OOF.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie']);t.core.save(out/'RESULT.json',dict(status='COMPLETE_OLD40_OOF',results=results,selected_epoch=best['epoch'],best_macro=best['macro'],wall_seconds=time.monotonic()-start,test_access=False));print(json.dumps(dict(name=name,selected_epoch=best['epoch'],best_macro=best['macro'])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='current');ap.add_argument('--radial',type=float,default=0);a=ap.parse_args();run(a.mode,a.radial)

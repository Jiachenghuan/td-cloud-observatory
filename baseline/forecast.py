import argparse
import copy
import time

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, balanced_accuracy_score,
                             precision_score, recall_score, brier_score_loss, confusion_matrix)
from torch import nn

from .common import ROOT, ART, save_json, seed_all, fingerprint


class TemporalHead(nn.Module):
    def __init__(self, feature_dim, mode='transformer', width=128):
        super().__init__()
        self.mode=mode
        self.proj=nn.Sequential(nn.Linear(feature_dim,width),nn.LayerNorm(width),nn.GELU())
        if mode=='transformer':
            layer=nn.TransformerEncoderLayer(width,4,width*2,dropout=.2,batch_first=True,norm_first=True)
            self.temporal=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            self.position=nn.Parameter(torch.randn(1,7,width)*.02)
        self.classifier=nn.Sequential(nn.LayerNorm(width),nn.Dropout(.2),nn.Linear(width,1))

    def forward(self,x):
        x=self.proj(x)
        if self.mode=='transformer':x=self.temporal(x+self.position)
        elif self.mode=='current':x=x[:,-1:]
        return self.classifier(x.mean(dim=1)).squeeze(-1)


def metrics(y,p,threshold=.5):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if not len(y):return dict(n=0)
    pred=p>=threshold
    return dict(n=len(y),positives=int(y.sum()),average_precision=float(average_precision_score(y,p)) if y.sum() else None,
        roc_auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
        f1=float(f1_score(y,pred,zero_division=0)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
        brier=float(brier_score_loss(y,p)),confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist(),threshold=float(threshold))


def select_threshold(y,p):
    # Threshold is selected from validation predictions only.
    choices=np.unique(np.r_[.5,p])
    return float(max(choices,key=lambda t:(f1_score(y,p>=t,zero_division=0),-abs(float(t)-.5))))


@torch.inference_mode()
def probabilities(model,x,mean,std):
    model.eval()
    return torch.cat([model(((b-mean)/std).to('cuda')).sigmoid().cpu() for b in x.float().split(128)]).numpy()


def load_head(path):
    c=torch.load(path,map_location='cpu',weights_only=False)
    model=TemporalHead(c['feature_dim'],c['mode'],c['width']).to('cuda')
    model.load_state_dict(c['model'])
    model.eval()
    return model,c


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['transformer','mean','current'],default='transformer')
    ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--patience',type=int,default=15)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--cache-dir',default='artifacts')
    ap.add_argument('--output-dir',default='runs/forecast')
    args=ap.parse_args();seed_all(args.seed)
    cache=torch.load(ROOT/args.cache_dir/'features_oracle.pt',map_location='cpu',weights_only=False)
    x=cache['features'].float(); records=cache['records'];y=torch.tensor([r['label'] for r in records],dtype=torch.float32)
    idx={s:torch.tensor([i for i,r in enumerate(records) if r['split']==s]) for s in ('train','val','test')}
    mean=x[idx['train']].mean((0,1));std=x[idx['train']].std((0,1)).clamp_min(.01)
    trainx=((x[idx['train']]-mean)/std).to('cuda');trainy=y[idx['train']].to('cuda')
    model=TemporalHead(x.shape[-1],args.mode).to('cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
    out=ROOT/args.output_dir/f'{args.mode}_seed{args.seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists():raise FileExistsError(f'Refusing to overwrite completed model: {out}')
    history=[];best=-1.;best_state=None;best_epoch=0;start=time.time();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,args.epochs+1):
        model.train();order=torch.randperm(len(trainx),device='cuda');total=0.
        for ids in order.split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            logits=model(trainx[ids]);loss=nn.functional.binary_cross_entropy_with_logits(logits,trainy[ids])
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(ids)
        scheduler.step()
        pv=probabilities(model,x[idx['val']],mean,std);yv=y[idx['val']].numpy()
        apv=float(average_precision_score(yv,pv))
        history.append(dict(epoch=epoch,train_loss=total/len(trainx),val_average_precision=apv))
        if apv>best+1e-6:
            best=apv;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f'{args.mode} epoch={epoch} loss={total/len(trainx):.4f} val_AP={apv:.4f} best_epoch={best_epoch}',flush=True)
        if epoch-best_epoch>=args.patience:break
    model.load_state_dict(best_state)
    pv=probabilities(model,x[idx['val']],mean,std)
    threshold=select_threshold(y[idx['val']].numpy(),pv)
    config=dict(model=best_state,feature_dim=x.shape[-1],width=128,mode=args.mode,mean=mean,std=std,threshold=threshold,
        best_epoch=best_epoch,seed=args.seed,feature_signature=cache['signature'],feature_model_commit=cache['model_commit'])
    torch.save(config,out/'best.pt')
    report=dict(mode=args.mode,best_epoch=best_epoch,threshold=threshold,history=history,seed=args.seed,
        seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        training_protocol='GT-centered train crops + two fixed random jitter views; no OOF detector crops yet',metrics={})
    for s in ('val','test'):
        ps=probabilities(model,x[idx[s]],mean,std);ys=y[idx[s]].numpy()
        report['metrics'][s]=metrics(ys,ps,threshold)
        report['metrics'][s+'_at_0.5']=metrics(ys,ps,.5)
        save_json(out/f'{s}_predictions.json',[dict(target_id=records[i]['target_id'],sample_id=records[i]['sample_id'],
                    storm_id=records[i]['storm_id'],label=int(y[i]),probability=float(p)) for i,p in zip(idx[s].tolist(),ps)])
    prevalence=float(y[idx['train']].mean())
    report['constant_prevalence_baseline']={s:metrics(y[idx[s]].numpy(),np.full(len(idx[s]),prevalence),.5) for s in ('val','test')}
    save_json(out/'results.json',report)
    print(report['metrics'],flush=True)


if __name__=='__main__':main()

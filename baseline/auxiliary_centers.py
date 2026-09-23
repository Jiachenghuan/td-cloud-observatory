"""Two-class frozen DINO center head using training-only track supervision."""
import time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from .common import ROOT,ART,manifest,read_json,save_json,seed_all
from .dense_center import CenterHead,targets_heatmap,focal_heatmap,decode
from .proposals import evaluate


def main():
    seed_all(42);out=ROOT/'runs/dense_center_auxiliary';out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists():raise FileExistsError(out)
    m=manifest();meta={s:read_json(ART/f'dense_center/{s}.json') for s in ['train','val']}
    arrays={s:np.load(ART/f'dense_center/{s}.npy',mmap_mode='r') for s in meta}
    assert meta['train']['signature']==meta['val']['signature']
    gt=defaultdict(lambda:[[],[]])
    for t in m['targets']:
        if t['split']=='train':gt[t['sample_id']][0].append(t['box'])
    additions=read_json(ART/'yolo_multitrack/provenance.json')
    for t in additions['added']:gt[t['sample_id']][t['label']].append(t['box'])
    labels=torch.stack([torch.stack([targets_heatmap(boxes) for boxes in gt[sid]]) for sid in meta['train']['samples']]).cuda()
    boxes=np.array([t['raw_box'] for t in m['targets'] if t['split']=='train']);box_size=np.median(boxes[:,2:]-boxes[:,:2],axis=0).tolist()
    ss=[s for s in m['samples'] if s['split']=='val'];tt=[t for t in m['targets'] if t['split']=='val']
    model=CenterHead(2).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.05)
    best=(-1.,-1.);best_epoch=0;history=[];start=time.time();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,41):
        model.train();order=np.random.permutation(len(arrays['train']));total=0.
        for i in range(0,len(order),8):
            ids=order[i:i+8];x=torch.from_numpy(np.array(arrays['train'][ids],copy=True)).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model.net(x.float())
            loss=focal_heatmap(logits.float(),labels[ids]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval();pred={}
        with torch.inference_mode():
            for i in range(0,len(arrays['val']),8):
                x=torch.from_numpy(np.array(arrays['val'][i:i+8],copy=True)).cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
                for sid,pp in zip(meta['val']['samples'][i:i+8],decode(logits.float(),box_size)):pred[sid]=pp
        metric=evaluate(pred,ss,tt);key=(metric['recall'],metric['image_all_targets_covered'])
        row=dict(epoch=epoch,train_loss=total/len(order),val_recall5=key[0],seconds=time.time()-start)
        history.append(row);save_json(out/'history.json',history)
        if key>best:
            best=key;best_epoch=epoch
            torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},signature=meta['train']['signature'],
                box_size=box_size,num_classes=2,epoch=epoch,metrics=metric,seed=42),out/'best.pt')
            save_json(out/'val_predictions.json',dict(predictions=pred,metrics=metric))
        print(row,'best',best_epoch,flush=True)
        if epoch>=12 and epoch-best_epoch>=10:break
    save_json(out/'resources.json',dict(seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        best_epoch=best_epoch,epochs=len(history),best_val_recall=best[0],concurrent_gpu_workload='YOLOE temporal training also active'))


if __name__=='__main__':main()

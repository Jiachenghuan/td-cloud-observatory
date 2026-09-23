"""Local center refinement with train-only jittered positives and mined negative crops."""
import argparse
import math
import time
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from .common import ROOT,ART,manifest,read_json,save_json,seed_all,fingerprint
from .features import local_model_hashes
from .dense_center import CenterHead,focal_heatmap
from .predict_detector import YOLO
from .proposals import combine,evaluate,nms_candidates


def local_crop(a,cx,cy):
    left=int(round(cx-96));top=int(round(cy-96));crop=np.zeros((3,192,192),np.float32)
    x0=max(0,left);x1=min(640,left+192);y0=max(0,top);y1=min(640,top+192)
    if x1>x0 and y1>y0:crop[:,y0-top:y1-top,x0-left:x1-left]=a[[0,3,6],y0:y1,x0:x1]
    return crop,left,top


class LocalEncoder:
    def __init__(self,signature):
        assert local_model_hashes(signature['model'])==signature['model_hashes']
        self.model=AutoModel.from_pretrained(signature['model'],local_files_only=True).cuda().eval().requires_grad_(False)
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]

    @torch.inference_mode()
    def encode(self,crops):
        x=torch.from_numpy(np.stack(crops)).cuda().flatten(0,1)[:,None].expand(-1,3,-1,-1)
        x=F.interpolate(x,size=(384,384),mode='bilinear',align_corners=False)
        with torch.autocast('cuda',dtype=torch.bfloat16):y=self.model(pixel_values=(x-self.mean)/self.std).last_hidden_state[:,5:]
        f=y.float().permute(0,2,1).reshape(len(crops),3,768,24,24)
        return torch.cat([f[:,0],f[:,0]-f[:,1:].mean(1)],1).half()


def candidate_bank():
    m=manifest();ss=[s for s in m['samples'] if s['split']=='val']
    keys=['yolo26n_s640_o0_t0','yoloe26s_s640_o0_t0','yoloe26s_s640_o0_t3']
    banks=[read_json(ART/f'proposals/{k}_val.json')['predictions'] for k in keys]
    banks.append(read_json(ROOT/'runs/dense_center_translate/val_predictions.json')['predictions'])
    return {s['id']:combine([b[s['id']] for b in banks],rank_score=True,k=20) for s in ss}


def extract(split):
    m=manifest();out=ART/'local_refiner';out.mkdir(parents=True,exist_ok=True)
    path=out/f'{split}.json'
    signature=dict(read_json(ART/'dense_center/train.json')['signature'],crop=192,input_size=384,local_version=1)
    if path.exists():
        assert read_json(path)['signature']==signature;return
    ss=[s for s in m['samples'] if s['split']==split];gt=defaultdict(list)
    for t in m['targets']:
        if t['split']==split:gt[t['sample_id']].append(t)
    bank=candidate_bank() if split=='val' else None
    miner=YOLO(ROOT/'runs/detection/yoloe26s_baseline/weights/best.pt') if split=='train' else None
    rng=np.random.default_rng(42);records=[]
    for s in ss:
        if split=='train':
            centers=[(np.array(t['box'][:2])+t['box'][2:])/2 for t in gt[s['id']]]
            for center in centers:
                for j in range(3):
                    c=center+(np.zeros(2) if j==0 else rng.uniform(-40,40,2))
                    records.append(dict(sample_id=s['id'],center=c.tolist(),score=1.))
            result=miner.predict(str(ROOT/s['image']),imgsz=640,conf=1e-5,max_det=20,device=0,verbose=False)[0]
            negative=0
            for b in result.boxes.xyxy.cpu().numpy():
                c=(b[:2]+b[2:])/2
                if min(np.linalg.norm(c-g) for g in centers)>100:
                    records.append(dict(sample_id=s['id'],center=c.tolist(),score=0.));negative+=1
                    if negative==2:break
        else:
            for p in bank[s['id']]:
                records.append(dict(sample_id=s['id'],center=((np.array(p['box'][:2])+p['box'][2:])/2).tolist(),
                    score=p['score'],original_box=p['box']))
    del miner
    arr=np.lib.format.open_memmap(out/f'{split}.npy',mode='w+',dtype=np.float16,shape=(len(records),1536,24,24))
    encoder=LocalEncoder(signature);sm={s['id']:s for s in ss};start=time.time();last_sid=None
    for i in range(0,len(records),4):
        crops=[]
        for r in records[i:i+4]:
            if r['sample_id']!=last_sid:
                a=np.load(ROOT/sm[r['sample_id']]['sequence'],allow_pickle=False);last_sid=r['sample_id']
            crop,left,top=local_crop(a,*r['center']);crops.append(crop);r['origin']=[left,top]
            # Only training labels form supervision. Validation labels stay outside feature generation.
            if split=='train':
                r['local_targets']=[]
                for t in gt[r['sample_id']]:
                    c=(np.array(t['box'][:2])+t['box'][2:])/2-np.array([left,top])
                    if np.all(c>=24) and np.all(c<168):r['local_targets'].append(c.tolist())
        arr[i:i+len(crops)]=encoder.encode(crops).cpu().numpy()
        if (i//4+1)%100==0:print(split,i+len(crops),len(records),round(time.time()-start,1),flush=True)
    arr.flush();save_json(path,dict(signature=signature,records=records,seconds=time.time()-start))


def local_target(points):
    yy,xx=np.mgrid[:96,:96];h=np.zeros((96,96),np.float32)
    for x,y in points:
        ix=int(np.clip(round(x/2-.5),0,95));iy=int(np.clip(round(y/2-.5),0,95))
        h=np.maximum(h,np.exp(-((xx-ix)**2+(yy-iy)**2)/18).astype(np.float32))
    return torch.from_numpy(h)


def proposals_from_local(records,peaks,box_size,alpha=.5,blend=1.):
    pred=defaultdict(list)
    for r,(prob,x,y) in zip(records,peaks):
        center=np.array(r['origin'])+np.array([x,y]);original=np.array(r['center'])
        center=original+blend*np.clip(center-original,-48,48)
        w,h=box_size;box=np.clip([center[0]-w/2,center[1]-h/2,center[0]+w/2,center[1]+h/2],0,640).tolist()
        score=max(r['score'],1e-8)**(1-alpha)*max(prob,1e-8)**alpha
        pred[r['sample_id']].append(dict(box=box,score=score))
    return {sid:nms_candidates(pp,.4,5) for sid,pp in pred.items()}


class LocalRefiner:
    def __init__(self,path):
        self.state=torch.load(path,map_location='cpu',weights_only=False)
        self.encoder=LocalEncoder(self.state['signature'])
        self.head=CenterHead().cuda().eval();self.head.load_state_dict(self.state['model'])

    @torch.inference_mode()
    def predict(self,sequence,candidates):
        records=[];peaks=[]
        for i in range(0,len(candidates),4):
            crops=[]
            for p in candidates[i:i+4]:
                c=(np.array(p['box'][:2])+p['box'][2:])/2
                crop,left,top=local_crop(sequence,*c);crops.append(crop)
                records.append(dict(sample_id='input',center=c.tolist(),origin=[left,top],score=p['score']))
            features=self.encoder.encode(crops)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=self.head(features)
            h=logits.float().sigmoid()[:,24:72,24:72];p,ids=h.flatten(1).max(1)
            peaks.extend([[float(a),float((b%48+24+.5)*2),float((b//48+24+.5)*2)] for a,b in zip(p.cpu(),ids.cpu())])
        return proposals_from_local(records,peaks,self.state['box_size'],self.state['alpha'],self.state['blend']).get('input',[])


def train(args):
    out=ROOT/'runs/local_refiner';out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists():raise FileExistsError(out)
    m=manifest();ss=[s for s in m['samples'] if s['split']=='val'];tt=[t for t in m['targets'] if t['split']=='val']
    arrays={s:np.load(ART/f'local_refiner/{s}.npy',mmap_mode='r') for s in ['train','val']}
    meta={s:read_json(ART/f'local_refiner/{s}.json') for s in arrays};assert meta['train']['signature']==meta['val']['signature']
    labels=torch.stack([local_target(r['local_targets']) for r in meta['train']['records']]).cuda()
    boxes=np.array([t['raw_box'] for t in m['targets'] if t['split']=='train']);box_size=np.median(boxes[:,2:]-boxes[:,:2],axis=0).tolist()
    model=CenterHead().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.05)
    best=(-1.,-1.);best_epoch=0;history=[];start=time.time();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,args.epochs+1):
        model.train();order=np.random.permutation(len(arrays['train']));total=0.
        for i in range(0,len(order),16):
            ids=order[i:i+16];x=torch.from_numpy(np.array(arrays['train'][ids],copy=True)).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
            loss=focal_heatmap(logits.float(),labels[ids]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval();peaks=[]
        with torch.inference_mode():
            for i in range(0,len(arrays['val']),16):
                x=torch.from_numpy(np.array(arrays['val'][i:i+16],copy=True)).cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
                # Refine only within +/-48 pixels of the candidate, not to arbitrary context objects.
                h=logits.float().sigmoid()[:,24:72,24:72];p,ids=h.flatten(1).max(1)
                peaks.extend([[float(a),float((b%48+24+.5)*2),float((b//48+24+.5)*2)] for a,b in zip(p.cpu(),ids.cpu())])
        trials=[]
        for alpha in [0.,.25,.5,.75,1.]:
            for blend in [.5,1.]:
                pred=proposals_from_local(meta['val']['records'],peaks,box_size,alpha,blend)
                metric=evaluate(pred,ss,tt);trials.append((metric,alpha,blend,pred))
        metric,alpha,blend,pred=max(trials,key=lambda t:(t[0]['recall'],t[0]['image_all_targets_covered']))
        key=(metric['recall'],metric['image_all_targets_covered'])
        row=dict(epoch=epoch,train_loss=total/len(order),val_recall5=key[0],alpha=alpha,blend=blend,seconds=time.time()-start)
        history.append(row);save_json(out/'history.json',history)
        if key>best:
            best=key;best_epoch=epoch
            torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},signature=meta['train']['signature'],
                box_size=box_size,epoch=epoch,metrics=metric,alpha=alpha,blend=blend),out/'best.pt')
            save_json(out/'val_predictions.json',dict(predictions=pred,metrics=metric))
        print(row,'best',best_epoch,flush=True)
        if epoch>=12 and epoch-best_epoch>=8:break
    save_json(out/'resources.json',dict(seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        best_epoch=best_epoch,epochs=len(history),best_val_recall=best[0],validation_trials=10*len(history)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--extract',choices=['train','val']);ap.add_argument('--epochs',type=int,default=30)
    args=ap.parse_args();seed_all(42)
    if args.extract:extract(args.extract)
    else:train(args)


if __name__=='__main__':main()

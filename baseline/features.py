"""Frozen visual features. Every cached view records its exact crop and source fingerprint."""
import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from transformers import AutoModel

from .common import ROOT, ART, manifest, read_json, save_json, seed_all, fingerprint


def local_model_hashes(model_id):
    path=Path(model_id)
    if not path.is_dir():return None
    files=[path/'config.json',*sorted(path.glob('*.safetensors'))]
    if not any(p.suffix=='.safetensors' for p in files):raise ValueError('Missing safetensors weights')
    hashes={}
    for p in files:
        with p.open('rb') as f:hashes[p.name]=hashlib.file_digest(f,'sha256').hexdigest()
    return hashes


def resolve_local_model(model_id, expected_hashes):
    """Locate a recorded encoder by content when its original absolute path moved."""
    original = Path(model_id)
    if original.is_dir():
        if local_model_hashes(original) != expected_hashes:
            raise ValueError(f'Visual encoder files changed: {original}')
        return str(original)
    candidates = [
        ROOT / 'runs/finetune_dinov3/transformer_seed42/backbone',
        ROOT / 'weights/dinov3-vitb16-pretrain-lvd1689m',
        ROOT / 'weights/dinov2-small',
    ]
    for candidate in candidates:
        if candidate.is_dir() and local_model_hashes(candidate) == expected_hashes:
            return str(candidate)
    raise FileNotFoundError(
        f'Cannot locate encoder for recorded path {model_id}; check model files and SHA-256 in the reproducibility guide')


def crop_sequence(sequence, center, crop_size=128, output_size=224):
    """Fixed geographical window, zero-padded at scene edges; oldest frame first."""
    cx, cy = center
    left, top = int(round(cx-crop_size/2)), int(round(cy-crop_size/2))
    out = np.zeros((7, crop_size, crop_size), dtype=np.float32)
    x0, x1 = max(0,left), min(640,left+crop_size)
    y0, y1 = max(0,top), min(640,top+crop_size)
    if x1>x0 and y1>y0:
        out[:,y0-top:y1-top,x0-left:x1-left]=sequence[:,y0:y1,x0:x1]
    x=torch.from_numpy(out[::-1].copy()).unsqueeze(1)
    return F.interpolate(x,size=(output_size,output_size),mode='bilinear',align_corners=False).expand(-1,3,-1,-1)


class Encoder:
    def __init__(self, model_id, size=224):
        self.model_id=model_id
        self.size=size
        self.hashes=local_model_hashes(model_id)
        self.model=AutoModel.from_pretrained(model_id,use_safetensors=True,
            local_files_only=Path(model_id).is_dir()).eval().to('cuda')
        self.model.requires_grad_(False)
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        self.commit=getattr(self.model.config,'_commit_hash',None)
        provenance=Path(model_id)/'provenance.json'
        if provenance.exists():self.commit=read_json(provenance)['commit']
        if self.commit is None and self.hashes:self.commit='local-sha256:'+fingerprint(self.hashes)
        # DINOv3 has 4 register tokens; DINOv2 small has none.
        self.patch_start=1+int(getattr(self.model.config,'num_register_tokens',0))

    @torch.inference_mode()
    def encode(self, crops):
        chunks=[]
        for batch in crops.split(14):
            batch=(batch.to('cuda')-self.mean)/self.std
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=self.model(pixel_values=batch).last_hidden_state
            features=torch.cat([y[:,0],y[:,self.patch_start:].mean(1)],dim=-1)
            chunks.append(features.float().cpu())
        return torch.cat(chunks)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',choices=['oracle','detections','perturb'],default='oracle')
    ap.add_argument('--model',default='weights/dinov2-small')
    ap.add_argument('--cache-dir',default='artifacts')
    ap.add_argument('--detections',default='artifacts/detections.json')
    ap.add_argument('--crop-size',type=int,default=128)
    ap.add_argument('--size',type=int,default=224)
    ap.add_argument('--train-views',type=int,default=3)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    seed_all(args.seed)
    m=manifest(); sm={s['id']:s for s in m['samples']}
    cache_dir=ROOT/args.cache_dir
    out=cache_dir/f'features_{args.kind}.pt'
    signature=dict(kind=args.kind,model=args.model,crop_size=args.crop_size,size=args.size,train_views=args.train_views,
                   seed=args.seed,manifest=m['fingerprint'],version=1,normalization='ImageNet mean/std, grayscale repeat',
                   representation='CLS concat mean patch tokens',history='fixed geographical window; no motion compensation')
    signature['model_files_sha256']=local_model_hashes(args.model)
    records=[]
    rng=np.random.default_rng(args.seed)
    if args.kind=='detections':
        d=read_json(ROOT/args.detections)
        assert d['manifest_fingerprint']==m['fingerprint']
        signature['detections']=fingerprint(d)
        for sid, preds in d['predictions'].items():
            for p in preds:
                if p['score']>=d['threshold']:
                    records.append(dict(**p, split=sm[sid]['split'], label=-1, variant='detected'))
    else:
        for t in m['targets']:
            if args.kind=='perturb' and t['split']!='test':continue
            if args.kind=='oracle':
                variants=[('clean',0.,0.)]
                if t['split']=='train':
                    variants += [(f'jitter_{i}',*rng.uniform(-.2,.2,2)) for i in range(args.train_views-1)]
            else:
                variants=[(f'shift_{mag:.1f}_{direction}',*(np.array(v)*mag))
                          for mag in [.1,.2,.3] for direction,v in [('left',(-1,0)),('right',(1,0)),('up',(0,-1)),('down',(0,1))]]
            for variant,dx,dy in variants:
                x0,y0,x1,y1=t['raw_box'];w=x1-x0;h=y1-y0
                box=[x0+dx*w,y0+dy*h,x1+dx*w,y1+dy*h]
                records.append(dict(**{k:v for k,v in t.items() if k not in ['id','box']},
                                    id=f"{t['id']}@{variant}",target_id=t['id'],box=box,variant=variant))
    if out.exists():
        old=torch.load(out,map_location='cpu',weights_only=False)
        if old['signature']==signature:
            print('Matching feature cache already exists',out,flush=True);return
        raise ValueError(f'Cache signature differs: move existing {out} explicitly before rebuilding.')
    encoder=Encoder(args.model,args.size)
    features=[];loaded=None;sequence=None
    start=time.time();torch.cuda.reset_peak_memory_stats()
    for i,r in enumerate(records):
        if loaded!=r['sample_id']:
            loaded=r['sample_id'];sequence=np.load(ROOT/sm[loaded]['sequence'],mmap_mode='r',allow_pickle=False)
        x0,y0,x1,y1=r['box'];center=((x0+x1)/2,(y0+y1)/2)
        crop=crop_sequence(sequence,center,args.crop_size,args.size)
        features.append(encoder.encode(crop).half())
        if (i+1)%50==0 or i+1==len(records):
            print(f'{args.kind}: {i+1}/{len(records)} views, {time.time()-start:.1f}s',flush=True)
    tensor=torch.stack(features) if features else torch.empty((0,7,encoder.model.config.hidden_size*2))
    out.parent.mkdir(exist_ok=True,parents=True)
    torch.save(dict(features=tensor,records=records,signature=signature,model_commit=encoder.commit),out)
    save_json(cache_dir/f'features_{args.kind}_metadata.json',dict(signature=signature,views=len(records),shape=list(tensor.shape),
        model_commit=encoder.commit,seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':main()

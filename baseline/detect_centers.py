"""Standalone Top-5 center detection from pixels, without labels or filename metadata."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel
from .common import ROOT, save_json, seed_all
from .features import local_model_hashes
from .dense_center import CenterHead, decode


class DenseCenterDetector:
    def __init__(self, checkpoint=ROOT/'runs/dense_center/best.pt'):
        self.checkpoint=Path(checkpoint).resolve()
        self.state=torch.load(self.checkpoint,map_location='cpu',weights_only=False)
        self.signature=self.state['signature']
        source=self.signature['model']
        if local_model_hashes(source)!=self.signature['model_hashes']:
            raise ValueError('DINOv3 source weights differ from training cache')
        if self.signature['frames']!=[0,3,6] or self.signature['size']!=640 or self.signature['version']!=1:
            raise ValueError('Unsupported feature configuration')
        self.backbone=AutoModel.from_pretrained(source,local_files_only=True,use_safetensors=True).cuda().eval().requires_grad_(False)
        if 'backbone_delta' in self.state:
            keys=set(self.state['backbone_delta'])
            expected={k for k,_ in self.backbone.named_parameters() if k.startswith(('layer.10.','layer.11.','norm.'))}
            if keys!=expected or self.state.get('prefix_quantization')!='float16':
                raise ValueError('Unexpected detection backbone adaptation')
            self.backbone.load_state_dict(self.state['backbone_delta'],strict=False)
            self.backbone.layer[9].register_forward_hook(lambda module,args,output:output.half().float())
        self.head=CenterHead(self.state.get('num_classes',1)).cuda().eval()
        self.head.load_state_dict(self.state['model'])
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]

    @torch.inference_mode()
    def predict(self, sequence):
        a=np.asarray(sequence)
        if a.shape!=(7,640,640) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
            raise ValueError('Expected finite [T,T-1,...,T-6] array (7,640,640) in [0,1]')
        x=torch.from_numpy(a[[0,3,6]].astype(np.float32)).cuda()[:,None].expand(-1,3,-1,-1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=self.backbone(pixel_values=(x-self.mean)/self.std).last_hidden_state[:,5:]
        f=y.float().permute(0,2,1).reshape(3,768,40,40)
        # Quantization matches the float16 training cache exactly.
        features=torch.cat([f[0],f[0]-f[1:].mean(0)],0).half()[None]
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=self.head(features)
        predictions=decode(logits.float(),self.state['box_size'],k=5)[0]
        assert len(predictions)<=5
        return predictions


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--sequence',required=True)
    ap.add_argument('--checkpoint',default=str(ROOT/'runs/dense_center/best.pt'))
    ap.add_argument('--output',default=str(ROOT/'runs/dense_center/inference.json'))
    args=ap.parse_args();seed_all(42)
    detector=DenseCenterDetector(args.checkpoint)
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    predictions=detector.predict(np.load(args.sequence,allow_pickle=False))
    torch.cuda.synchronize()
    result=dict(sequence=str(Path(args.sequence).resolve()),checkpoint=str(detector.checkpoint),
        max_proposals=5,predictions=predictions,seconds=time.perf_counter()-start,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        score_semantics='Uncalibrated center heatmap score; not development probability')
    save_json(args.output,result)
    print(args.output)


if __name__=='__main__':main()

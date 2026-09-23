"""Locked, pixel-only detector with an enforced five-box output budget."""
import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .predict_detector import YOLO
from .common import ROOT,read_json,save_json,seed_all
from .detect_centers import DenseCenterDetector
from .proposals import combine


def file_sha256(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class ProposalDetector:
    def __init__(self,recipe):
        self.recipe=read_json(recipe) if isinstance(recipe,(str,Path)) else recipe
        if self.recipe['max_proposals']!=5:raise ValueError('This protocol requires a maximum of five boxes')
        self.models={}
        for source in self.recipe['sources']:
            path=ROOT/source['weights']
            if file_sha256(path)!=source['sha256']:raise ValueError(f'Weight hash mismatch: {path}')
            if source['weights'] not in self.models:
                self.models[source['weights']]=DenseCenterDetector(path) if source['kind']=='dense' else YOLO(path)
        self.refiner=None
        if 'refiner' in self.recipe:
            from .local_refiner import LocalRefiner
            refiner=self.recipe['refiner'];path=ROOT/refiner['weights']
            if file_sha256(path)!=refiner['sha256']:raise ValueError('Local refiner hash mismatch')
            self.refiner=LocalRefiner(path)

    def predict(self,sequence):
        a=np.asarray(sequence)
        if a.shape!=(7,640,640) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
            raise ValueError('Expected (7,640,640) finite normalized infrared sequence in reverse chronological order')
        groups=[]
        for source in self.recipe['sources']:
            model=self.models[source['weights']]
            if source['kind']=='dense':pp=model.predict(a)
            else:
                if source.get('temporal_channels'):
                    im=Image.fromarray((a[source['temporal_channels']].transpose(1,2,0)*255).astype(np.uint8))
                else:im=Image.fromarray((a[source['frame']]*255).astype(np.uint8)).convert('RGB')
                r=model.predict(im,imgsz=source['size'],conf=source['conf'],iou=source['iou'],
                    max_det=source['max_det'],classes=source.get('classes'),device=0,verbose=False,nms=False if source['one_to_one'] else None)[0]
                pp=[dict(box=b,score=float(c)) for b,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist())]
                if source.get('motion_radius'):
                    from .motion_proposals import estimate_flow,warp_proposals
                    pp=warp_proposals(pp,estimate_flow(a,source['frame']),source['motion_radius'])
            groups.append(pp)
        if self.recipe.get('direct_top5'):
            if len(groups)!=1 or self.refiner:raise ValueError('Direct mode requires one detector and no refiner')
            selected=sorted(groups[0],key=lambda p:p['score'],reverse=True)[:5]
        else:
            selected=combine(groups,weights=self.recipe['weights'],fixed_size=self.recipe['fixed_size'],
                rank_score=self.recipe['rank_score'],k=20 if self.refiner else 5)
        if self.refiner:selected=self.refiner.predict(a,selected)
        if len(selected)>5:raise AssertionError('Proposal budget exceeded')
        return [dict(box=p['box'],score=p['score']) for p in selected]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sequence',required=True)
    ap.add_argument('--recipe',default='runs/yoloe_top5/locked_recipe.json')
    ap.add_argument('--output',default='runs/yoloe_top5/inference.json')
    args=ap.parse_args();seed_all(42);detector=ProposalDetector(ROOT/args.recipe)
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    predictions=detector.predict(np.load(args.sequence,allow_pickle=False));torch.cuda.synchronize()
    save_json(ROOT/args.output,dict(sequence=str(Path(args.sequence).resolve()),recipe=args.recipe,
        max_proposals=5,predictions=predictions,seconds=time.perf_counter()-start,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        score_semantics='Fusion ranking score; not a calibrated probability'))
    print(args.output)


if __name__=='__main__':main()

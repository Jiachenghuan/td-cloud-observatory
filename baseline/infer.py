"""End-to-end inference from a 7-frame NPY only; no annotations or manifest are loaded."""
import argparse
import numpy as np
import torch
from PIL import Image

from .common import ROOT, ART, read_json, save_json
from .predict_detector import YOLO
from .features import Encoder, crop_sequence
from .forecast import load_head, probabilities


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--sequence', required=True)
    ap.add_argument('--detector', default='runs/detection/yolo26n_baseline/weights/best.pt')
    ap.add_argument('--head', default='runs/forecast/transformer_seed42/best.pt')
    ap.add_argument('--detector-threshold',type=float,default=None)
    ap.add_argument('--detections-config',default='artifacts/detections.json')
    ap.add_argument('--proposal-recipe',default=None,help='Optional frozen Top-5 detection recipe')
    ap.add_argument('--output',default='runs/inference/prediction.json')
    args=ap.parse_args();torch.set_num_threads(4)
    a=np.load(args.sequence,allow_pickle=False)
    assert a.shape==(7,640,640) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    threshold=args.detector_threshold
    if threshold is None and args.proposal_recipe is None:
        profile=read_json(ROOT/args.detections_config)
        assert (ROOT/profile['weights']).resolve()==(ROOT/args.detector).resolve(), 'Pass the detection profile matching this detector'
        threshold=profile['threshold']
    head,ckpt=load_head(ROOT/args.head)
    signature=ckpt['feature_signature']
    if args.proposal_recipe:
        from .proposal_detector import ProposalDetector
        detector=ProposalDetector(ROOT/args.proposal_recipe)
        proposals=detector.predict(a)
    else:
        detector=YOLO(ROOT/args.detector)
        # Match the floor-to-uint8 convention observed in provided PNGs.
        current=Image.fromarray((np.clip(a[0],0,1)*255).astype(np.uint8)).convert('RGB')
        r=detector.predict(current,imgsz=640,conf=threshold,iou=.5,max_det=5,device=0,verbose=False)[0]
        proposals=[dict(box=b,score=c) for b,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist())]
    assert len(proposals)<=5
    records=[]
    if proposals:
        encoder=Encoder(signature['model'],signature['size'])
        assert encoder.commit==ckpt['feature_model_commit']
        if signature.get('model_files_sha256'):
            assert encoder.hashes==signature['model_files_sha256'],'Model files changed since training'
        for proposal in proposals:
            box,score=proposal['box'],proposal['score']
            x0,y0,x1,y1=box
            crop=crop_sequence(a,((x0+x1)/2,(y0+y1)/2),signature['crop_size'],signature['size'])
            # Match float16 feature-cache precision used in training/evaluation.
            f=encoder.encode(crop).half().unsqueeze(0)
            p=float(probabilities(head,f,ckpt['mean'],ckpt['std'])[0])
            records.append(dict(box_xyxy=box,detection_score=float(score),exceed_td_probability=p,
                predicted_class='exceed_td' if p>=ckpt['threshold'] else 'not_exceed_td'))
    save_json(ROOT/args.output,dict(sequence=str(args.sequence),detector=None if args.proposal_recipe else str(args.detector),head=str(args.head),
        detector_threshold=threshold,forecast_threshold=ckpt['threshold'],predictions=records,
        proposal_recipe=args.proposal_recipe,max_proposals=5,
        note='Model probabilities are uncalibrated initial-baseline outputs. No ground-truth position was supplied.'))
    print(records,flush=True)


if __name__=='__main__':main()

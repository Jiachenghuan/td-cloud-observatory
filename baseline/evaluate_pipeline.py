import argparse
from collections import defaultdict

import numpy as np
import torch

from .common import ROOT, ART, manifest, read_json, save_json, match_predictions, fingerprint
from .forecast import load_head, probabilities, metrics


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--head',required=True)
    ap.add_argument('--cache-dir',default='artifacts')
    ap.add_argument('--detections',default='artifacts/detections.json')
    ap.add_argument('--output-dir',default=None);args=ap.parse_args()
    cache_dir=ROOT/args.cache_dir
    model,c=load_head(ROOT/args.head);m=manifest()
    cache=torch.load(cache_dir/'features_detections.pt',map_location='cpu',weights_only=False)
    for key in ['model','manifest','crop_size','size','normalization','representation','history']:
        assert cache['signature'][key]==c['feature_signature'][key],key
    assert cache['model_commit']==c['feature_model_commit']
    assert cache['signature'].get('model_files_sha256')==c['feature_signature'].get('model_files_sha256')
    assert cache['signature']['manifest']==m['fingerprint']
    assert cache['signature']['detections']==fingerprint(read_json(ROOT/args.detections)), 'Detection profile and cache differ'
    p=probabilities(model,cache['features'],c['mean'],c['std']) if len(cache['features']) else []
    pred=defaultdict(list);gt=defaultdict(list)
    for r,prob in zip(cache['records'],p):pred[r['sample_id']].append(dict(**r,probability=float(prob),predicted_class=int(prob>=c['threshold'])))
    for t in m['targets']:gt[t['sample_id']].append(t)
    reports={};details=[]
    for split in ('val','test'):
        tp=fp=fn=correct=0;yy=[];pp=[]
        for s in [s for s in m['samples'] if s['split']==split]:
            pairs,missed=match_predictions(pred[s['id']],gt[s['id']],.5)
            fn+=len(missed)
            for r,t in pairs:
                if t is None:
                    fp+=1;details.append(dict(**r,matched_target=None));continue
                tp+=1;yy.append(t['label']);pp.append(r['probability'])
                correct+=int(t['label']==r['predicted_class'])
                details.append(dict(**r,matched_target=t['id'],true_label=t['label']))
        # Wrong class consumes one prediction and one ground-truth target, hence FP+FN.
        wrong=tp-correct;ctp=correct;cfp=fp+wrong;cfn=fn+wrong
        reports[split]=dict(detection_tp=tp,detection_fp=fp,detection_fn=fn,correct_localization_and_class=correct,
            class_aware_tp=ctp,class_aware_fp=cfp,class_aware_fn=cfn,
            class_aware_precision=ctp/max(ctp+cfp,1),class_aware_recall=ctp/max(ctp+cfn,1),
            class_aware_f1=2*ctp/max(2*ctp+cfp+cfn,1),conditional_forecast_metrics=metrics(yy,pp,c['threshold']))
    out=ROOT/args.output_dir if args.output_dir else (ROOT/args.head).parent
    save_json(out/'pipeline_results.json',dict(metrics=reports,matching_iou=.5,
        detector_threshold=read_json(ROOT/args.detections)['threshold'],forecast_threshold=c['threshold'],
        limitation='Conditional forecasting metrics exclude missed/unmatched targets; class-aware metrics include them. Initial train crops use GT+jitter.',
        predictions=details))
    if (cache_dir/'features_perturb.pt').exists():
        pc=torch.load(cache_dir/'features_perturb.pt',map_location='cpu',weights_only=False)
        assert pc['model_commit']==c['feature_model_commit']
        for key in ['model','manifest','crop_size','size']:assert pc['signature'][key]==c['feature_signature'][key]
        probs=probabilities(model,pc['features'],c['mean'],c['std']);groups=defaultdict(list)
        for r,prob in zip(pc['records'],probs):groups[r['variant']].append((r['label'],float(prob)))
        save_json(out/'perturbation_results.json',{k:metrics([x[0] for x in v],[x[1] for x in v],c['threshold']) for k,v in groups.items()})
    print(reports,flush=True)


if __name__=='__main__':main()

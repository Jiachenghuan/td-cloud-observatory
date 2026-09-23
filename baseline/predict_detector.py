import argparse
import os
from collections import defaultdict
from .common import ROOT, ART, manifest, save_json, match_predictions
os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'.cache/ultralytics')
os.environ['YOLO_OFFLINE'] = 'true'
from ultralytics import YOLO, settings
from ultralytics.models.yolo.detect import DetectionValidator
settings.update({'sync': False})


def score_threshold(preds, samples, targets, threshold):
    by_sample = defaultdict(list)
    for t in targets:
        by_sample[t['sample_id']].append(t)
    tp = fp = fn = 0
    for s in samples:
        pp = [p for p in preds[s['id']] if p['score'] >= threshold]
        matches, missed = match_predictions(pp, by_sample[s['id']])
        tp += sum(g is not None for _,g in matches)
        fp += sum(g is None for _,g in matches)
        fn += len(missed)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1), f1=2*tp/max(2*tp+fp+fn,1))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--output', default='artifacts/detections.json')
    ap.add_argument('--data',default='artifacts/yolo/dataset.yaml')
    ap.add_argument('--metrics-dir',default='artifacts')
    ap.add_argument('--eval-project',default='runs/detection_eval')
    args=ap.parse_args()
    m=manifest(); model=YOLO(args.weights)
    predictions={}
    for split in ('val','test'):
        samples=[s for s in m['samples'] if s['split']==split]
        for s, r in zip(samples, model.predict([str(ROOT/s['image']) for s in samples], imgsz=640, conf=.001,
                                     iou=.5, max_det=20, device=0, batch=8, stream=True, verbose=False)):
            predictions[s['id']]=[dict(id=f"{s['id']}@{i}", sample_id=s['id'], box=b, score=float(c))
                                for i,(b,c) in enumerate(zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()))]
        # Fused YOLOE fine-tunes use the ordinary detection validator, without loading text encoders again.
        result=model.val(validator=DetectionValidator,data=str(ROOT/args.data), split=split, imgsz=640, batch=8, workers=0, device=0,
                         conf=.001, iou=.5, max_det=20, plots=True, project=str(ROOT/args.eval_project),name=split)
        save_json(ROOT/args.metrics_dir/f'detector_{split}_ultralytics.json', result.results_dict)
    val_samples=[s for s in m['samples'] if s['split']=='val']
    val_targets=[t for t in m['targets'] if t['split']=='val']
    grid=[.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9]
    stats=[(t,score_threshold(predictions,val_samples,val_targets,t)) for t in grid]
    threshold, val_metrics=max(stats,key=lambda x:(x[1]['f1'],x[0]))
    metrics={split:score_threshold(predictions,[s for s in m['samples'] if s['split']==split],
                                   [t for t in m['targets'] if t['split']==split], threshold) for split in ('val','test')}
    save_json(ROOT/args.output,dict(weights=str(args.weights), manifest_fingerprint=m['fingerprint'],threshold=threshold,
        matching_iou=.5, threshold_selection='validation F1 only', metrics=metrics, predictions=predictions))
    print(metrics, 'threshold', threshold, flush=True)


if __name__=='__main__':main()

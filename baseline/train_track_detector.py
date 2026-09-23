"""Train YOLOE with training-only additional track labels, select by actual Recall@5."""
import argparse
import copy
import os
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from .common import ROOT,ART,manifest,read_json,save_json,seed_all
from .audit_track_supervision import tracks_by_time
from .train_yoloe import YOLOE,LocalYOLOEPETrainer
from .proposals import evaluate
from ultralytics.models.yolo.detect import DetectionPredictor


def prepare(temporal=False):
    m=manifest();out=ART/('yolo_temporal' if temporal else 'yolo_multitrack');gt=defaultdict(list)
    for t in m['targets']:
        if t['split']=='train':gt[t['sample_id']].append(t)
    tracks=tracks_by_time();added=[]
    for sid,ts in gt.items():
        s=next(s for s in m['samples'] if s['id']==sid);src=ROOT/s['image'];dst=out/'images/train'/src.name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            if temporal:
                a=np.load(ROOT/s['sequence'],allow_pickle=False)
                Image.fromarray((a[[0,3,6]].transpose(1,2,0)*255).astype(np.uint8)).save(dst)
            else:os.link(src,dst)
        boxes=[(0,t['box']) for t in ts];known={t['storm_id'] for t in ts}
        for r in tracks[ts[0]['time']]:
            if r['storm'] in known or r['grade'] not in [2,3,4,5]:continue
            cx=(r['lon']-108.5)*640/70;cy=(55.5-r['lat'])*640/70
            if not (0<=cx<640 and 0<=cy<640):continue
            b=np.clip([cx-640/28,cy-640/28,cx+640/28,cy+640/28],0,640).tolist()
            cls=0 if r['grade']==2 else 1;boxes.append((cls,b));added.append(dict(sample_id=sid,box=b,label=cls,track=r))
        lines=[]
        for cls,(x0,y0,x1,y1) in boxes:
            lines.append(f'{cls} {(x0+x1)/1280:.9f} {(y0+y1)/1280:.9f} {(x1-x0)/640:.9f} {(y1-y0)/640:.9f}')
        label=out/'labels/train'/f'{src.stem}.txt';label.parent.mkdir(parents=True,exist_ok=True)
        label.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Keep validation annotations exactly as supplied. No additional test labels or track inputs.
    val_path=ART/'yolo/images/val'
    if temporal:
        val_path=out/'images/val';val_path.mkdir(parents=True,exist_ok=True)
        label_path=out/'labels/val';label_path.mkdir(parents=True,exist_ok=True)
        for s in m['samples']:
            if s['split']!='val':continue
            src=ROOT/s['image'];dst=val_path/src.name
            if not dst.exists():
                a=np.load(ROOT/s['sequence'],allow_pickle=False)
                Image.fromarray((a[[0,3,6]].transpose(1,2,0)*255).astype(np.uint8)).save(dst)
            source_label=ART/'yolo/labels/val'/f'{src.stem}.txt'
            (label_path/source_label.name).write_bytes(source_label.read_bytes())
    save_json(out/'dataset.yaml',dict(path=str(out),train='images/train',val=str(val_path),
        names={'0':'tropical depression','1':'tropical storm or typhoon'}))
    save_json(out/'provenance.json',dict(manifest=m['fingerprint'],added=added,original_training_targets=sum(map(len,gt.values())),
        added_td=sum(r['label']==0 for r in added),added_strong=sum(r['label']==1 for r in added),
        validation_labels='unchanged',test_labels='unchanged',inference_inputs='pixels only',
        image_channels=[0,3,6] if temporal else [0,0,0]))
    return out/'dataset.yaml'


class RecallTrainer(LocalYOLOEPETrainer):
    def validate(self):
        old_best=self.best_fitness
        metrics,_=super().validate()
        m=manifest();ss=[s for s in m['samples'] if s['split']=='val'];tt=[t for t in m['targets'] if t['split']=='val']
        predictor=DetectionPredictor(overrides=dict(imgsz=640,conf=1e-5,iou=.5,max_det=5,classes=[0],device=0,
            verbose=False,save=False,mode='predict',task='detect',half=False))
        # Inference may fuse modules; never let it mutate the EMA used for continued training.
        candidate=copy.deepcopy(self.ema.ema).float().eval();pred={}
        for i in range(0,len(ss),4):
            batch=ss[i:i+4];by_name={(ROOT/s['image']).name:s['id'] for s in batch}
            rr=predictor(source=[str(Path(self.data['val'])/Path(s['image']).name) for s in batch],model=candidate)
            for r in rr:
                sid=by_name[os.path.basename(r.path)]
                pred[sid]=[dict(box=b,score=float(c)) for b,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist())]
        metric=evaluate(pred,ss,tt);fitness=metric['recall'];metrics['metrics/Recall5_TD']=fitness
        self.best_fitness=max(float(old_best) if old_best is not None else -1.,fitness)
        if old_best is None or fitness>old_best:
            save_json(self.save_dir/'val_top5_predictions.json',dict(predictions=pred,metrics=metric,epoch=self.epoch+1))
        log=self.save_dir/'recall5_history.json';history=read_json(log) if log.exists() else []
        history.append(dict(epoch=self.epoch+1,recall5=fitness,hits=metric['hits']))
        save_json(log,history);print('TOP5_SELECTION',history[-1],flush=True)
        return metrics,fitness


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=50);ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--temporal',action='store_true')
    args=ap.parse_args();seed_all(42);data=prepare(args.temporal)
    if args.prepare_only:return
    out=ROOT/'runs/detection'/('yoloe26s_temporal_r5' if args.temporal else 'yoloe26s_multitrack_r5')
    if out.exists():raise FileExistsError(out)
    model=YOLOE('yoloe-26s.yaml',task='detect').load(str(ROOT/'weights/yoloe/yoloe-26s-seg.pt'))
    start=time.time();torch.cuda.reset_peak_memory_stats()
    model.train(trainer=RecallTrainer,data=str(data),epochs=args.epochs,imgsz=640,batch=8,device=0,workers=0,
        amp=True,optimizer='AdamW',lr0=.0003,lrf=.1,weight_decay=.0005,nbs=16,warmup_epochs=2,patience=12,
        seed=42,deterministic=True,hsv_h=0.,hsv_s=0.,hsv_v=.05,degrees=0.,translate=.05,scale=.15,
        fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,copy_paste=0.,erasing=0.,
        project=str(ROOT/'runs/detection'),name=out.name,exist_ok=False,plots=False,save=True,save_period=5)
    save_json(out/'resource_usage.json',dict(seconds=time.time()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        selection='Validation target Recall@5, IoU>=0.5, class 0 only'))


if __name__=='__main__':main()

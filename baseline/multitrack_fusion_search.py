"""Validation-only comparison of class filtering and multi-model proposal diversity."""
import itertools
import numpy as np
from PIL import Image
from .common import ROOT,ART,manifest,read_json,save_json,seed_all
from .predict_detector import YOLO
from .proposals import combine,evaluate


def main():
    seed_all(42);m=manifest();ss=[s for s in m['samples'] if s['split']=='val'];tt=[t for t in m['targets'] if t['split']=='val']
    out=ART/'multitrack_fusion';out.mkdir(exist_ok=True)
    path='runs/detection/yoloe26s_multitrack_r5/weights/best.pt';banks={}
    for frame in [0,3,6]:
        for classes in [[0],None]:
            key=f'new_t{frame}_'+('td' if classes else 'all');p=out/f'{key}_val.json'
            if not p.exists():
                model=YOLO(ROOT/path);pred={}
                for i in range(0,len(ss),4):
                    batch=ss[i:i+4]
                    images=[Image.fromarray((np.load(ROOT/s['sequence'],mmap_mode='r')[frame]*255).astype(np.uint8)).convert('RGB') for s in batch]
                    rr=model.predict(images,imgsz=640,conf=1e-5,iou=.5,max_det=100,classes=classes,device=0,verbose=False)
                    for s,r in zip(batch,rr):pred[s['id']]=[dict(box=b,score=float(c)) for b,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist())]
                save_json(p,dict(predictions=pred,recipe=dict(weights=path,size=640,frame=frame,classes=classes,one_to_one=False,conf=1e-5,iou=.5,max_det=100),manifest=m['fingerprint']))
            banks[key]=read_json(p)
            print(key,evaluate(banks[key]['predictions'],ss,tt)['recall'],flush=True)
    for key,source in [('old_current','yoloe26s_s640_o0_t0'),('old_past','yoloe26s_s640_o0_t3'),('yolo26','yolo26n_s640_o0_t0')]:
        banks[key]=read_json(ART/f'proposals/{source}_val.json')
    banks['dense']=dict(predictions=read_json(ROOT/'runs/dense_center_translate/val_predictions.json')['predictions'],
        recipe=dict(kind='dense',weights='runs/dense_center_translate/best.pt'))
    groups=[]
    for key in ['new_t0_td','new_t0_all']:
        companions=['old_current','old_past','yolo26','dense',key.replace('t0','t3')]
        groups.append([key])
        groups.extend([[key,*subset] for n in [1,2] for subset in itertools.combinations(companions,n)])
        groups.append([key,'old_current','old_past','yolo26','dense'])
    boxes=np.array([t['raw_box'] for t in m['targets'] if t['split']=='train']);size=np.median(boxes[:,2:]-boxes[:,:2],axis=0).tolist()
    trials=[]
    for group in groups:
        for rank in [False,True]:
            for fixed in [None,size]:
                pred={s['id']:combine([banks[k]['predictions'][s['id']] for k in group],rank_score=rank,fixed_size=fixed,k=5) for s in ss}
                metric=evaluate(pred,ss,tt)
                trials.append(dict(sources=group,source_recipes=[banks[k]['recipe'] for k in group],rank_score=rank,fixed_size=fixed,
                    metrics={k:v for k,v in metric.items() if k!='details'}))
    trials.sort(key=lambda r:(r['metrics']['recall'],r['metrics']['image_all_targets_covered'],-len(r['sources'])),reverse=True)
    save_json(out/'selection.json',dict(trials=len(trials),ranked=trials));print('BEST',trials[:3],flush=True)


if __name__=='__main__':main()

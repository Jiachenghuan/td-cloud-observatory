"""Validation-only proposal experiments; test inference requires an explicitly locked recipe."""
import argparse
import itertools
import time
from pathlib import Path
import numpy as np
from PIL import Image
from .common import ROOT, ART, manifest, read_json, save_json, seed_all, fingerprint
from .predict_detector import YOLO
from .proposals import evaluate, combine


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--generate',action='store_true');args=ap.parse_args()
    seed_all(42);m=manifest();samples=[s for s in m['samples'] if s['split']=='val'];targets=[t for t in m['targets'] if t['split']=='val']
    out=ART/'proposals';out.mkdir(exist_ok=True,parents=True)
    if args.generate:
        for name,weights in [('yolo26n','runs/detection/yolo26n_baseline/weights/best.pt'),('yoloe26s','runs/detection/yoloe26s_baseline/weights/best.pt')]:
            for size,one_to_one,frame in [(640,False,0),(960,False,0),(1280,False,0),(640,True,0),(640,False,3),(640,False,6)]:
                variant=f'{name}_s{size}_o{int(one_to_one)}_t{frame}'
                path=out/f'{variant}_val.json'
                if path.exists():continue
                model=YOLO(ROOT/weights);preds={};start=time.time()
                for start_i in range(0,len(samples),4):
                    batch=samples[start_i:start_i+4]
                    if frame==0:images=[str(ROOT/s['image']) for s in batch]
                    else:images=[Image.fromarray((np.load(ROOT/s['sequence'],mmap_mode='r')[frame]*255).astype(np.uint8)).convert('RGB') for s in batch]
                    rr=model.predict(images,imgsz=size,conf=1e-5,iou=.5,max_det=100,device=0,batch=4,verbose=False,
                        nms=False if one_to_one else None)
                    for s,r in zip(batch,rr):preds[s['id']]=[dict(box=b,score=float(c)) for b,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist())]
                recipe=dict(weights=weights,size=size,one_to_one=one_to_one,frame=frame,conf=1e-5,iou=.5,max_det=100)
                save_json(path,dict(predictions=preds,recipe=recipe,manifest=m['fingerprint'],seconds=time.time()-start))
                print(variant,evaluate(preds,samples,targets)['recall'],flush=True)
    banks={p.stem.removesuffix('_val'):read_json(p) for p in out.glob('*_val.json')}
    train_boxes=np.array([t['raw_box'] for t in m['targets'] if t['split']=='train'])
    size=np.median(train_boxes[:,2:]-train_boxes[:,:2],axis=0).tolist()
    results=[]
    # Keep the predeclared search small: individual views, pairs, all current views, and temporal groups.
    keys=list(banks);groups=[(key,) for key in keys]+list(itertools.combinations(keys,2))
    groups += [tuple(k for k in keys if k.endswith('_t0')),tuple(keys)]
    for selected in groups:
        for fixed in (False,True):
            for rank in (False,True):
                pp={s['id']:combine([banks[key]['predictions'][s['id']] for key in selected],
                    fixed_size=size if fixed else None,k=5,rank_score=rank) for s in samples}
                metrics=evaluate(pp,samples,targets)
                results.append(dict(sources=list(selected),fixed_size=size if fixed else None,rank_score=rank,
                    metrics={k:v for k,v in metrics.items() if k!='details'}))
        if len(results)%40==0:print('Search trials',len(results),'best',max(r['metrics']['recall'] for r in results),flush=True)
    results.sort(key=lambda x:(x['metrics']['recall'],x['metrics']['image_all_targets_covered'],-len(x['sources'])),reverse=True)
    save_json(out/'validation_search.json',dict(protocol='Recall@5 IoU>=0.5; validation only; at most 20 raw candidates/view before fusion',trials=len(results),ranked=results))
    print('TOP',results[:5],flush=True)


if __name__=='__main__':main()

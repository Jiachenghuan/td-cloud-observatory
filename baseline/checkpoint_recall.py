"""Select existing detection checkpoints by validation Recall@5, not AP fitness."""
from PIL import Image
import numpy as np
from .common import ROOT,ART,manifest,save_json,seed_all
from .predict_detector import YOLO
from .proposals import evaluate


def main():
    seed_all(42);m=manifest();ss=[s for s in m['samples'] if s['split']=='val'];tt=[t for t in m['targets'] if t['split']=='val']
    out=ART/'checkpoint_recall';out.mkdir(exist_ok=True);results=[]
    for name in ['yolo26n_baseline','yoloe26s_baseline']:
        paths=list((ROOT/'runs/detection'/name/'weights').glob('epoch*.pt'))+[(ROOT/'runs/detection'/name/'weights/last.pt')]
        for path in paths:
            model=YOLO(path);pred={}
            for i in range(0,len(ss),4):
                batch=ss[i:i+4]
                rr=model.predict([str(ROOT/s['image']) for s in batch],imgsz=640,conf=1e-5,iou=.5,max_det=100,device=0,verbose=False)
                for s,r in zip(batch,rr):pred[s['id']]=[dict(box=b,score=float(c)) for b,c in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist())]
            metric=evaluate(pred,ss,tt);key=name+'_'+path.stem
            save_json(out/f'{key}_val.json',dict(predictions=pred,recipe=dict(weights=str(path.relative_to(ROOT)),size=640,frame=0,one_to_one=False,conf=1e-5,iou=.5,max_det=100),manifest=m['fingerprint']))
            row=dict(name=key,weights=str(path.relative_to(ROOT)),metrics={k:v for k,v in metric.items() if k!='details'});results.append(row);print(row,flush=True)
    results.sort(key=lambda r:r['metrics']['recall'],reverse=True);save_json(out/'selection.json',results)


if __name__=='__main__':main()

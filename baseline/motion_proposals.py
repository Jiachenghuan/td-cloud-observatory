"""Pixel-only median optical-flow compensation for historical detector proposals."""
import cv2
import numpy as np
from .common import ROOT,ART,manifest,read_json,save_json
from .proposals import combine,evaluate


def estimate_flow(sequence,frame):
    cv2.setNumThreads(4)
    prev=cv2.resize(sequence[frame].astype(np.float32)*255,(320,320))
    current=cv2.resize(sequence[0].astype(np.float32)*255,(320,320))
    return cv2.calcOpticalFlowFarneback(prev,current,None,.5,4,25,4,7,1.5,0)


def warp_proposals(proposals,flow,radius=48):
    result=[]
    for p in proposals:
        b=np.array(p['box']);cx,cy=(b[:2]+b[2:])/4;r=radius/2
        x0=max(0,int(cx-r));x1=min(320,int(cx+r)+1);y0=max(0,int(cy-r));y1=min(320,int(cy+r)+1)
        patch=flow[y0:y1,x0:x1]
        delta=np.clip(2*np.median(patch.reshape(-1,2),axis=0),-24,24) if patch.size else np.zeros(2)
        result.append(dict(box=np.clip(b+np.tile(delta,2),0,640).tolist(),score=p['score']))
    return result


def main():
    m=manifest();ss=[s for s in m['samples'] if s['split']=='val'];tt=[t for t in m['targets'] if t['split']=='val']
    original=read_json(ART/'proposals/yoloe26s_s640_o0_t3_val.json')
    banks={r:{} for r in [32,48,64]}
    for s in ss:
        a=np.load(ROOT/s['sequence'],allow_pickle=False);flow=estimate_flow(a,3)
        for radius in banks:banks[radius][s['id']]=warp_proposals(original['predictions'][s['id']],flow,radius)
    fixed=[read_json(ART/'proposals/yolo26n_s640_o0_t0_val.json')['predictions'],
        read_json(ART/'proposals/yoloe26s_s640_o0_t0_val.json')['predictions'],
        read_json(ROOT/'runs/dense_center_translate/val_predictions.json')['predictions']]
    trials=[]
    for radius,bank in banks.items():
        save_json(ART/f'proposals/yoloe26s_motion{radius}_val.json',dict(predictions=bank,
            recipe=dict(original['recipe'],motion_radius=radius),manifest=m['fingerprint']))
        for selection in [[0],[0,1],[0,2],[0,1,2]]:
            for rank in [False,True]:
                pred={s['id']:combine([fixed[j][s['id']] for j in selection]+[bank[s['id']]],rank_score=rank,k=5) for s in ss}
                metric=evaluate(pred,ss,tt)
                trials.append(dict(radius=radius,selection=selection,rank_score=rank,metrics={k:v for k,v in metric.items() if k!='details'}))
    trials.sort(key=lambda r:r['metrics']['recall'],reverse=True)
    save_json(ART/'proposals/motion_search.json',dict(trials=len(trials),ranked=trials));print(trials[:3])


if __name__=='__main__':main()

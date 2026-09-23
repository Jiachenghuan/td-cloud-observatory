"""Validation-only bounded comparison of dense centers and existing detector views."""
import argparse
import itertools
import numpy as np
from .common import ROOT,ART,manifest,read_json,save_json
from .proposals import combine,evaluate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--center',default='runs/dense_center')
    args=ap.parse_args();m=manifest()
    ss=[s for s in m['samples'] if s['split']=='val'];tt=[t for t in m['targets'] if t['split']=='val']
    keys=['yolo26n_s640_o0_t0','yoloe26s_s640_o0_t0','yoloe26s_s640_o0_t3']
    banks={k:read_json(ART/f'proposals/{k}_val.json')['predictions'] for k in keys}
    banks['dense']=read_json(ROOT/args.center/'val_predictions.json')['predictions']
    boxes=np.array([t['raw_box'] for t in m['targets'] if t['split']=='train'])
    size=np.median(boxes[:,2:]-boxes[:,:2],axis=0).tolist()
    results=[]
    for n in range(1,4):
        for group in itertools.combinations(keys,n):
            selected=['dense',*group]
            for weight in [.5,1.,2.]:
                for rank in [False,True]:
                    for fixed in [None,size]:
                        weights=[weight]+[1.]*(len(selected)-1)
                        pred={s['id']:combine([banks[k][s['id']] for k in selected],weights=weights,
                            fixed_size=fixed,rank_score=rank,k=5) for s in ss}
                        metric=evaluate(pred,ss,tt)
                        results.append(dict(sources=selected,weights=weights,rank_score=rank,fixed_size=fixed,
                            metrics={k:v for k,v in metric.items() if k!='details'}))
    results.sort(key=lambda r:(r['metrics']['recall'],r['metrics']['image_all_targets_covered'],-len(r['sources'])),reverse=True)
    save_json(ROOT/args.center/'fusion_search.json',dict(trials=len(results),ranked=results))
    print(results[:3])


if __name__=='__main__':main()

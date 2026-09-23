"""Budgeted object proposals: Recall@K is distinct from COCO AR over multiple IoUs."""
from collections import defaultdict
import numpy as np
from .common import iou, match_predictions


def evaluate(predictions, samples, targets, k=5, threshold=.5):
    gt=defaultdict(list)
    for t in targets:gt[t['sample_id']].append(t)
    hit=total=all_hit=any_hit=nb=0;details=[]
    for s in samples:
        pp=sorted(predictions.get(s['id'],[]),key=lambda p:p['score'],reverse=True)[:k]
        pairs,missed=match_predictions(pp,gt[s['id']],threshold)
        correct=sum(t is not None for _,t in pairs)
        hit+=correct;total+=len(gt[s['id']]);all_hit+=not missed;any_hit+=correct>0;nb+=len(pp)
        details.append(dict(sample_id=s['id'],targets=len(gt[s['id']]),hits=correct,
            missed=[t['id'] for t in missed],proposal_count=len(pp)))
    return dict(recall=hit/max(total,1),hits=hit,targets=total,images=len(samples),
        image_all_targets_covered=all_hit/max(len(samples),1),image_any_target_covered=any_hit/max(len(samples),1),
        mean_proposals=nb/max(len(samples),1),proposal_precision=hit/max(nb,1),k=k,iou=threshold,details=details)


def nms_candidates(candidates,threshold=.4,k=5):
    kept=[]
    for p in sorted(candidates,key=lambda p:p['score'],reverse=True):
        if all(iou(p['box'],q['box'])<threshold for q in kept):kept.append(p)
        if len(kept)>=k:break
    return kept


def combine(groups,weights=None,fusion_iou=.5,fixed_size=None,k=5,rank_score=False):
    """Weighted box fusion across independent inference views, followed by budgeted NMS."""
    candidates=[];weights=weights or [1.]*len(groups)
    for source,(group,weight) in enumerate(zip(groups,weights)):
        for rank,p in enumerate(sorted(group,key=lambda p:p['score'],reverse=True)[:20]):
            box=np.array(p['box'],float)
            if fixed_size:
                cx,cy=(box[:2]+box[2:])/2;w,h=fixed_size
                box=np.clip([cx-w/2,cy-h/2,cx+w/2,cy+h/2],0,640)
            score=weight*((1/(rank+1)) if rank_score else p['score'])
            candidates.append(dict(box=box.tolist(),score=score,source=source))
    clusters=[]
    for p in sorted(candidates,key=lambda x:x['score'],reverse=True):
        if clusters:
            boxes=np.array([c['box'] for c in clusters]);b=np.array(p['box'])
            inter=np.prod(np.maximum(0,np.minimum(boxes[:,2:],b[2:])-np.maximum(boxes[:,:2],b[:2])),axis=1)
            overlaps=inter/np.maximum(np.prod(boxes[:,2:]-boxes[:,:2],axis=1)+np.prod(b[2:]-b[:2])-inter,1e-12)
            j=int(np.argmax(overlaps))
        else:overlaps=[];j=-1
        if j>=0 and overlaps[j]>=fusion_iou:
            c=clusters[j]
            # A view can contribute at most one vote to a spatial cluster.
            if p['source'] in c['sources']:continue
            c['box']=((np.array(c['box'])*c['score']+np.array(p['box'])*p['score'])/(c['score']+p['score'])).tolist()
            c['score']+=p['score'];c['sources'].append(p['source'])
        else:clusters.append(dict(box=p['box'],score=p['score'],sources=[p['source']]))
    return nms_candidates(clusters,.4,k)

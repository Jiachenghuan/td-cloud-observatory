"""Independent numerical audit of the completed A/B experiment artifacts."""
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score,brier_score_loss,f1_score

from .common import ROOT,read_json,save_json,manifest
from .teacher_comparison import sha256 as file_sha256


def independent_counts(predictions,samples,targets,detector_threshold,class_threshold):
    per_image=defaultdict(list);truth=defaultdict(list)
    for p in predictions:
        assert np.isfinite(p['probability']) and 0<=p['probability']<=1
        if p['score']>=detector_threshold:per_image[p['sample_id']].append(p)
    for t in targets:truth[t['sample_id']].append(t)
    total=matched=correct=0
    for sample in samples:
        ps=sorted(per_image[sample['id']],key=lambda p:p['score'],reverse=True)
        assert len(ps)<=5
        used=set()
        for p in ps:
            total+=1
            gt=truth[sample['id']]
            if not gt:continue
            boxes=np.asarray([t['box'] for t in gt],dtype=np.float64);box=np.asarray(p['box'],dtype=np.float64)
            intersection=np.maximum(0,np.minimum(boxes[:,2:],box[2:])-np.maximum(boxes[:,:2],box[:2])).prod(1)
            area=(boxes[:,2:]-boxes[:,:2]).prod(1);pred_area=np.prod(box[2:]-box[:2])
            overlaps=intersection/np.maximum(area+pred_area-intersection,1e-12)
            for index in used:overlaps[index]=-1
            best=overlaps.max()
            if best<.5:continue
            index=int(np.flatnonzero(overlaps==best)[-1]);used.add(index);matched+=1
            correct+=int(int(p['probability']>=class_threshold)==gt[index]['label'])
    return dict(predicted_boxes=total,detection_tp=matched,detection_fp=total-matched,
        detection_fn=len(targets)-matched,correct_localization_and_class=correct,wrong_forecast=matched-correct,
        class_aware_precision=correct/max(total,1),class_aware_recall=correct/max(len(targets),1),
        class_aware_f1=2*correct/max(total+len(targets),1),fpi=(total-matched)/max(len(samples),1))


def main():
    root=ROOT/'runs/pre_reconstruction/forecast_regions';m=manifest();checks=[]
    for arm in ('A','B'):
        state=read_json(root/f'selected_{arm}.json');recipe=read_json(root/f'pipeline_{arm}.json')
        assert file_sha256(ROOT/recipe['head'])==recipe['head_sha256']
        assert state['use_region_features']==(arm=='B')
        reported=read_json(root/f'results_{arm}.json')['metrics'];system=read_json(root/f'system_{arm}.json')
        for split in ('val','test'):
            targets=[t for t in m['targets'] if t['split']==split];samples=[s for s in m['samples'] if s['split']==split]
            truth={t['id']:t for t in targets};preds=read_json(root/f'{arm}_{split}_predictions.json')
            assert len(preds)==len(truth) and {p['target_id'] for p in preds}==set(truth)
            y=[truth[p['target_id']]['label'] for p in preds];p=[r['probability'] for r in preds]
            assert np.isfinite(p).all() and np.min(p)>=0 and np.max(p)<=1
            numbers=dict(average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p),
                         f1=f1_score(y,np.asarray(p)>=state['threshold']))
            for key,value in numbers.items():assert abs(value-reported[split][key])<1e-10,(arm,split,key)
            candidates=read_json(root/f'{arm}_yoloe_{split}_predictions.json')
            for mode,threshold in [('coverage',0.),('balanced',recipe['balanced_detection_threshold'])]:
                counts=independent_counts(candidates,samples,targets,threshold,state['threshold'])
                for key,value in counts.items():assert abs(value-system[split][mode][key])<1e-10,(arm,split,mode,key)
                checks.append(dict(arm=arm,split=split,mode=mode,status='passed',**counts))
    save_json(ROOT/'runs/pre_reconstruction/independent_metric_verification.json',
              dict(status='passed',oracle_metric_checks=12,full_system_configurations=len(checks),checks=checks))
    print('Independent paired oracle and all eight full-system configurations verified.',flush=True)
    return checks


if __name__=='__main__':main()

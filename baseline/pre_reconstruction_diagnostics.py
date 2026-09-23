"""Read-only diagnostic stress tests; no threshold or model selection on test."""
from collections import defaultdict
import numpy as np
import torch

from .common import ROOT,read_json,save_json,manifest,match_predictions
from .forecast import TemporalHead,metrics
from .forecast_regularized import predict_from_state
from .pre_reconstruction_eval import evaluate_system
from .oof_detection import connected_groups


def event_bootstrap_recall(predictions, samples, targets, repeats=2000):
    components=connected_groups(samples,targets)
    component_by_sample={sid:index for index,group in enumerate(components) for sid in group}
    grouped=defaultdict(lambda:[0,0])
    by_sid=defaultdict(list)
    for t in targets: by_sid[t['sample_id']].append(t)
    for s in samples:
        matches,missed=match_predictions(predictions[s['id']],by_sid[s['id']],.5)
        for _,t in matches:
            if t:
                grouped[component_by_sample[s['id']]][0]+=1
                grouped[component_by_sample[s['id']]][1]+=1
        for t in missed: grouped[component_by_sample[s['id']]][1]+=1
    values=np.array(list(grouped.values()))
    rng=np.random.default_rng(42)
    sums=values[rng.integers(0,len(values),size=(repeats,len(values)))].sum(1)
    recalls=sums[:,0]/sums[:,1]
    return dict(events=len({t['storm_id'] for t in targets}),observation_groups=len(values),replicates=repeats,seed=42,
                method='storm and overlapping-hour connected-cluster percentile bootstrap',
                low=float(np.quantile(recalls,.025)),high=float(np.quantile(recalls,.975)))


def main():
    torch.set_num_threads(4)
    m=manifest()
    out=ROOT/'runs/pre_reconstruction/diagnostics'
    report=dict(manifest=m['fingerprint'],selection=False,
                note='Existing test set stress tests only; no selection or retuning. Fixed crop side is 128 pixels.')
    config=torch.load(ROOT/'runs/finetune_dinov3/transformer_seed42/best.pt',map_location='cpu',weights_only=False)
    head=TemporalHead(config['feature_dim'],config['mode'],config['width'])
    head.load_state_dict(config['model']);head.eval()
    def predict(x):
        with torch.inference_mode():
            return torch.cat([head((b.float()-config['mean'])/config['std']).sigmoid()
                              for b in x.split(128)]).numpy()
    oracle=torch.load(ROOT/'artifacts/dinov3_finetune/features_oracle.pt',map_location='cpu',weights_only=False)
    ids=[i for i,r in enumerate(oracle['records']) if r['split']=='test']
    x=oracle['features'][ids];y=[oracle['records'][i]['label'] for i in ids]
    report['history_stress']={name:metrics(y,predict(z),config['threshold']) for name,z in [
        ('chronological_7h',x),('repeat_current',x[:,-1:].expand(-1,7,-1)),('reverse_order',x.flip(1)),
        ('repeat_oldest',x[:,:1].expand(-1,7,-1))]}
    perturb=torch.load(ROOT/'artifacts/dinov3_finetune/features_perturb.pt',map_location='cpu',weights_only=False)
    groups=defaultdict(list)
    for i,r in enumerate(perturb['records']): groups[r['variant'].split('_')[1]].append(i)
    pp=predict(perturb['features'])
    report['center_offset']={'0.0':metrics(y,predict(x),config['threshold'])}
    for magnitude,ix in sorted(groups.items()):
        report['center_offset'][magnitude]=metrics([perturb['records'][i]['label'] for i in ix],pp[ix],config['threshold'])
    report['center_offset_note']='Offsets are fractions of original GT box width/height; pool four directions per target (not independent new targets).'
    report['box_scale']={}
    for split in ('val','test'):
        samples=[s for s in m['samples'] if s['split']==split];targets=[t for t in m['targets'] if t['split']==split]
        preds=read_json(ROOT/f'runs/pre_reconstruction/evaluation/yoloe_finetuned_{split}_predictions.json')
        rows={}
        for scale in (.75,1.,1.25,1.5):
            changed=[]
            for p in preds:
                x0,y0,x1,y1=p['box'];cx,cy=(x0+x1)/2,(y0+y1)/2
                w,h=(x1-x0)*scale,(y1-y0)*scale
                b=[max(0,cx-w/2),max(0,cy-h/2),min(640,cx+w/2),min(640,cy+h/2)]
                changed.append(dict(p,box=b))
            value=evaluate_system(changed,samples,targets,config['threshold'])
            rows[str(scale)]={k:v for k,v in value.items() if k not in ('details','conditional_forecast')}
        report['box_scale'][split]=rows
    report['box_scale_note']='Detection geometry stress only. The raw-image forecast uses fixed-size crops at box centers, so resizing a centered box does not alter that branch; SAM masks can change and are not asserted invariant.'
    samples=[s for s in m['samples'] if s['split']=='test'];targets=[t for t in m['targets'] if t['split']=='test']
    report['detection_recall_ci95']=event_bootstrap_recall(read_json(ROOT/'runs/yoloe_top5/test_evaluation.json')['predictions'],samples,targets)
    p=predict(x)
    bins=[]
    for i in range(5):
        mask=(p>=i/5)&(p<((i+1)/5) if i<4 else p<=1.)
        bins.append(dict(low=i/5,high=(i+1)/5,n=int(mask.sum()),
                         mean_probability=float(p[mask].mean()) if mask.any() else None,
                         observed_frequency=float(np.asarray(y)[mask].mean()) if mask.any() else None))
    report['calibration_bins']=bins
    save_json(out/'results.json',report)
    print('CPU diagnostics complete; no model or threshold was changed.',flush=True)


if __name__=='__main__':main()

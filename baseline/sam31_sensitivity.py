"""Validation-only prompt stress test. Never aggregate masks into new labels."""
import argparse
from datetime import datetime, timezone

import numpy as np

from .common import ROOT,read_json,save_json,manifest,fingerprint
from .sam31_adapter import Sam31Segmenter
from .sam31_dataset import OUT as MASK_ROOT

OUT=ROOT/'runs/pre_reconstruction/diagnostics/sam31_prompt_sensitivity'
VARIANTS={'left_20pct':(-.2,0,1.),'right_20pct':(.2,0,1.),'up_20pct':(0,-.2,1.),
          'down_20pct':(0,.2,1.),'scale_075':(0,0,.75),'scale_125':(0,0,1.25)}


def prepare():
    plan=read_json(MASK_ROOT/'jobs.json');m=manifest();sm={s['id']:s for s in m['samples']}
    seen=set();chosen=[]
    for job in plan['jobs']:
        if job['source']!='yoloe' or job['split']!='val':continue
        events=set(sm[job['sample_id']]['events'])
        if events-seen:
            chosen.append(job);seen|=events
    content=dict(source_plan_signature=plan['signature'],split='val',
        selection='First manifest-ordered validation image covering each not-yet-covered storm; no labels or outcomes used',
        variants=VARIANTS,jobs=chosen,events=sorted(seen),
        locked_at_utc=datetime.now(timezone.utc).isoformat(),truth_reconstruction=False,
        purpose='Sensitivity only; no prompt selection, no mask averaging, no pseudo-label export')
    content['signature']=fingerprint({k:v for k,v in content.items() if k!='locked_at_utc'})
    if (OUT/'plan.json').exists():
        if read_json(OUT/'plan.json')['signature']!=content['signature']:raise ValueError('Diagnostic plan changed')
    else:save_json(OUT/'plan.json',content)
    print('Locked validation-only prompt diagnostic:',len(chosen),'images,',len(seen),'events',flush=True)


def modify(proposals,dx,dy,scale):
    result=[]
    for p in proposals:
        x0,y0,x1,y1=p['box'];w,h=x1-x0,y1-y0;cx,cy=(x0+x1)/2+dx*w,(y0+y1)/2+dy*h
        box=np.clip([cx-scale*w/2,cy-scale*h/2,cx+scale*w/2,cy+scale*h/2],0,640).tolist()
        result.append(dict(p,box=box))
    return result


def run():
    plan=read_json(OUT/'plan.json');engine=None;all_rows=[]
    for job in plan['jobs']:
        with np.load(MASK_ROOT/'yoloe'/job['key']/'masks.npz',allow_pickle=False) as data:baseline=data['masks']
        sequence=np.load(ROOT/job['sequence'],allow_pickle=False)
        for name,(dx,dy,scale) in plan['variants'].items():
            path=OUT/'cases'/f"{job['key']}_{name}.json"
            if path.exists():
                result=read_json(path)
                if result['plan_signature']!=plan['signature']:raise ValueError('Changed stress test cache')
            else:
                if engine is None:engine=Sam31Segmenter(ROOT/'weights/sam3.1/sam3.1_multiplex.pt')
                masks,metadata=engine.segment(sequence,modify(job['proposals'],dx,dy,scale))
                union=np.logical_or(baseline,masks).sum((2,3));intersection=np.logical_and(baseline,masks).sum((2,3))
                values=np.divide(intersection,union,out=np.full(union.shape,np.nan),where=union>0)
                result=dict(plan_signature=plan['signature'],sample_id=job['sample_id'],variant=name,
                            candidate_frame_pairs=int(union.size),nonempty_union_pairs=int((union>0).sum()),
                            agreement_sum=float(np.nansum(values)),
                            mean_prediction_iou=float(np.nanmean(values)) if np.isfinite(values).any() else None,
                            nonempty_frames=int(masks.any((2,3)).sum()),seconds=metadata['seconds'],
                            peak_reserved_gib=metadata['peak_reserved_gib'],truth_reconstruction=False)
                save_json(path,result)
                print('DONE',job['key'],name,round(result['mean_prediction_iou'] or 0,3),flush=True)
            all_rows.append(result)
    summary=dict(plan_signature=plan['signature'],validation_images=len(plan['jobs']),events=len(plan['events']),
                 truth_reconstruction=False,
                 note='IoU between two model predictions under changed prompts, not segmentation accuracy. Both-empty pairs excluded. No model or prompt selected from these diagnostics.',variants={})
    for name in plan['variants']:
        rows=[r for r in all_rows if r['variant']==name];n=sum(r['nonempty_union_pairs'] for r in rows)
        summary['variants'][name]=dict(mean_prediction_iou=sum(r['agreement_sum'] for r in rows)/max(n,1),
             nonempty_frame_fraction=sum(r['nonempty_frames'] for r in rows)/sum(r['candidate_frame_pairs'] for r in rows),
             total_pairs=sum(r['candidate_frame_pairs'] for r in rows),nonempty_union_pairs=n,
             peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows))
    save_json(OUT/'results.json',summary)
    print('Validation prompt sensitivity complete.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
    prepare() if a.prepare else run()


if __name__=='__main__':main()

"""Diagnostics of actual candidate masks, never a segmentation accuracy score."""
from collections import defaultdict
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .common import ROOT,read_json,save_json,manifest
from .sam31_dataset import OUT as MASK_ROOT


def candidate_statistics(masks):
    areas=masks.sum((1,2)).astype(np.float64)
    unions=np.logical_or(masks[:-1],masks[1:]).sum((1,2))
    intersections=np.logical_and(masks[:-1],masks[1:]).sum((1,2))
    temporal=np.divide(intersections,unions,out=np.full(6,np.nan),where=unions>0)
    return dict(nonempty_frames=int((areas>0).sum()),areas=areas.astype(int).tolist(),
        mean_area_fraction=float(areas.mean()/(640*640)),max_area_fraction=float(areas.max()/(640*640)),
        mean_adjacent_mask_iou=float(np.nanmean(temporal)) if np.isfinite(temporal).any() else None,
        warning_empty_history=bool((areas==0).all()),warning_large_mask=bool(areas.max()>.25*640*640))


def main():
    plan=read_json(MASK_ROOT/'jobs.json')
    cache=torch.load(ROOT/'artifacts/pre_reconstruction/features_yoloe.pt',map_location='cpu',weights_only=False)
    report=dict(manifest=plan['manifest'],mask_plan_signature=plan['signature'],
                note='Temporal IoU measures agreement between model predictions at adjacent hours, NOT agreement with pixel ground truth.',
                candidates=[],splits={})
    jobs=[j for j in plan['jobs'] if j['source']=='yoloe']
    by_job={j['key']:j for j in jobs}
    for job in jobs:
        folder=MASK_ROOT/'yoloe'/job['key']
        if not (folder/'status.json').exists(): raise RuntimeError('Run all YOLOE validation/test masks first')
        with np.load(folder/'masks.npz',allow_pickle=False) as npz:masks=npz['masks']
        for i,(p,ms) in enumerate(zip(job['proposals'],masks)):
            record=cache['records'][p['record_index']]
            report['candidates'].append(dict(sample_id=job['sample_id'],split=job['split'],rank=record['rank'],
                matched=record['matched'],label=record['label'],job_key=job['key'],proposal_index=i,**candidate_statistics(ms)))
    for split in ('val','test'):
        rows=[r for r in report['candidates'] if r['split']==split]
        stats={}
        for label,predicate in [('all',lambda _:True),('matched',lambda r:r['matched']),('unmatched',lambda r:not r['matched'])]:
            selected=[r for r in rows if predicate(r)]
            stats[label]=dict(candidates=len(selected),nonempty_frame_fraction=sum(r['nonempty_frames'] for r in selected)/(7*len(selected)),
                entirely_empty=sum(r['warning_empty_history'] for r in selected),large_region=sum(r['warning_large_mask'] for r in selected),
                median_area_fraction=float(np.median([r['mean_area_fraction'] for r in selected])),
                mean_adjacent_mask_iou=float(np.mean([r['mean_adjacent_mask_iou'] for r in selected if r['mean_adjacent_mask_iou'] is not None])))
        report['splits'][split]=stats
    # A reproducible audit contact sheet, explicitly including weak examples.
    rows=[r for r in report['candidates'] if r['split']=='test']
    selected=[]
    for reason,key in [('Largest predicted region',lambda r:-r['max_area_fraction']),
                       ('Fewest nonempty frames',lambda r:r['nonempty_frames']),
                       ('Lowest adjacent agreement',lambda r:r['mean_adjacent_mask_iou'] if r['mean_adjacent_mask_iou'] is not None else -1)]:
        selected.append((reason,sorted(rows,key=key)[0]))
    events=set()
    for row in sorted(rows,key=lambda r:(not r['matched'],r['sample_id'],r['rank'])):
        event=row['sample_id'].split('/')[1].split('_')[0]
        if event not in events:
            selected.append(('Matched candidate' if row['matched'] else 'Unmatched candidate',row));events.add(event)
        if len(selected)>=9:break
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
    canvas=Image.new('RGB',(3*340,9*270+95),(18,31,39));draw=ImageDraw.Draw(canvas)
    draw.text((20,16),'SAM 3.1 | Actual infrared candidates | Quality audit',font=font,fill=(225,237,230))
    draw.text((20,45),'Prediction consistency only. No pixel ground truth. Rows selected by fixed diagnostic rules.',font=small,fill=(141,163,170))
    for row_index,(reason,row) in enumerate(selected):
        job=by_job[row['job_key']];seq=np.load(ROOT/job['sequence'],allow_pickle=False)
        with np.load(MASK_ROOT/'yoloe'/job['key']/'masks.npz',allow_pickle=False) as data:ms=data['masks'][row['proposal_index']]
        for col,t in enumerate((6,3,0)):
            pixels=np.stack([seq[t]*255]*3,-1)
            pixels[ms[t]]=pixels[ms[t]]*.5+np.array([52,195,182])*.5
            im=Image.fromarray(pixels.astype(np.uint8)).resize((238,238))
            x=col*340+12;y=80+row_index*270
            canvas.paste(im,(x,y));draw.text((x+247,y+6),f'T-{t}h',font=small,fill=(211,223,215))
            draw.text((x+247,y+32),f'{row["areas"][t]} px',font=small,fill=(145,172,172))
            if col==0:draw.text((x,y+241),f'{reason} | rank {row["rank"]+1}',font=small,fill=(193,210,203))
            elif col==1:draw.text((x,y+241),job['sample_id'].split('/')[1][:30],font=small,fill=(145,172,172))
    out=ROOT/'runs/pre_reconstruction/diagnostics'
    canvas.save(out/'sam31_audit.jpg',quality=93)
    report['contact_sheet_selection']=[dict(reason=reason,**row) for reason,row in selected]
    save_json(out/'mask_diagnostics.json',report)
    print(report['splits'],flush=True)


if __name__=='__main__':main()

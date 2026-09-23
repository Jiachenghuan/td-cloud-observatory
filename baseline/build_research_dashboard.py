"""Generate a standalone, offline dashboard from real evaluation artifacts."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import hashlib

import cv2
import numpy as np
from PIL import Image

from .common import ROOT,manifest,read_json,save_json
from .sam31_dataset import OUT as MASK_ROOT


def mask_paths(masks):
    paths=[]
    for mask in masks:
        frames=[]
        for frame in mask:
            contours,_=cv2.findContours(frame.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            pieces=[]
            for c in contours:
                points=cv2.approxPolyDP(c,1.,True).reshape(-1,2)
                if len(points)>2:
                    pieces.append('M'+'L'.join(f'{x},{y}' for x,y in points)+'Z')
            frames.append(''.join(pieces))
        paths.append(frames)
    return paths


def main():
    m=manifest()
    out=ROOT/'runs/pre_reconstruction/dashboard'
    assets=out/'assets';assets.mkdir(parents=True,exist_ok=True)
    base=read_json(ROOT/'runs/pre_reconstruction/evaluation/yoloe_finetuned_results.json')
    summary=read_json(ROOT/'runs/pre_reconstruction/evaluation/summary.json')
    teacher=read_json(ROOT/'runs/teacher_comparison/comparison.json')
    diagnostics=read_json(ROOT/'runs/pre_reconstruction/diagnostics/results.json')
    forecast_comparison=[]
    for key,name,path,protocol in [
        ('dinov2','DINOv2-S + Transformer','runs/forecast/transformer_seed42/results.json','冻结骨干；原框＋扰动'),
        ('dinov3','DINOv3-B + Transformer','runs/forecast_dinov3/transformer_seed42/results.json','冻结骨干；原框＋扰动'),
        ('finetuned','微调 DINOv3 + Transformer','runs/finetune_dinov3/transformer_seed42/results.json','末两层微调；原框＋扰动'),
        ('regularized','DINOv3 + 正则化预测头','runs/pre_reconstruction/forecast/results.json','冻结骨干；原框＋扰动＋OOF')]:
        result=read_json(ROOT/path)
        forecast_comparison.append(dict(key=key,name=name,protocol=protocol,source=path,metrics=result['metrics']))
    historical_heads=[]
    for folder,name in [('forecast','DINOv2-S'),('forecast_dinov3','DINOv3-B')]:
        for mode,label in [('current','当前帧头'),('mean','历史均值头')]:
            path=f'runs/{folder}/{mode}_seed42/results.json'
            historical_heads.append(dict(name=name+' + '+label,source=path,metrics=read_json(ROOT/path)['metrics']))
    targets=defaultdict(list)
    for t in m['targets']: targets[t['sample_id']].append(t)
    details={mode:defaultdict(list) for mode in ('coverage','balanced')}
    for mode,group in details.items():
        for d in base['splits']['test'][mode]['details']: group[d['sample_id']].append(d)
    mask_jobs={j['sample_id']:j for j in read_json(MASK_ROOT/'jobs.json')['jobs'] if j['source']=='yoloe' and j['split']=='test'}
    cases=[]
    for index,sample in enumerate(s for s in m['samples'] if s['split']=='test'):
        sid=sample['id'];ts=targets[sid]
        frames=[]
        sequence=None
        for t in range(7):
            path=assets/f'case_{index:03d}_{t}.jpg'
            if not path.exists():
                if sequence is None: sequence=np.load(ROOT/sample['sequence'],allow_pickle=False)
                Image.fromarray((sequence[t]*255).astype(np.uint8)).save(path,quality=88)
            frames.append(f'assets/{path.name}')
        job=mask_jobs[sid];folder=MASK_ROOT/'yoloe'/job['key']
        masks=None;metadata=None
        if (folder/'status.json').exists():
            metadata=read_json(folder/'status.json')
            with np.load(folder/'masks.npz',allow_pickle=False) as loaded:
                masks=mask_paths(loaded['masks'])
        cases.append(dict(index=index,id=sid,storm=','.join(sample['events']),time=ts[0]['time'],
            frames=frames,targets=ts,predictions={mode:details[mode][sid] for mode in details},
            masks=masks,mask_metadata=metadata))
    paired_path=ROOT/'runs/pre_reconstruction/forecast_regions/summary.json'
    paired=read_json(paired_path) if paired_path.exists() else None
    paired_modes={arm:read_json(paired_path.parent/f'selected_{arm}.json')['mode'] for arm in ('A','B')} if paired else None
    if paired:
        for arm in ('A','B'):
            forecast_comparison.append(dict(key='paired'+arm,name='成对 '+arm+('：DINOv3 原图' if arm=='A' else '：DINOv3 + SAM 区域'),
                protocol='冻结骨干；911 原框＋641 OOF；'+('当前帧' if paired_modes[arm]=='current' else '历史均值'),
                source=f'runs/pre_reconstruction/forecast_regions/results_{arm}.json',metrics=paired['paired'][arm]))
        for case in cases: case['paired_predictions']={}
        for arm in ('A','B'):
            system=read_json(ROOT/f'runs/pre_reconstruction/forecast_regions/system_{arm}.json')
            grouped={mode:defaultdict(list) for mode in ('coverage','balanced')}
            for mode,groups in grouped.items():
                for prediction in system['test'][mode]['details']: groups[prediction['sample_id']].append(prediction)
            for case in cases: case['paired_predictions'][arm]={mode:groups[case['id']] for mode,groups in grouped.items()}
    source=ROOT/'baseline/dashboard'
    for name in ('index.html','style.css','frames.js','app.js'): shutil.copyfile(source/name,out/name)
    for name in ('PLAN.md', 'README.md'):
        document=out.parent/name
        if document.exists(): shutil.copyfile(document,out/name)
    resource_path=ROOT/'runs/pre_reconstruction/resources/sam31_gpu.json'
    uncertainty_path=ROOT/'runs/pre_reconstruction/forecast_regions/paired_uncertainty.json'
    sensitivity_path=ROOT/'runs/pre_reconstruction/diagnostics/sam31_prompt_sensitivity/results.json'
    verification_path=ROOT/'runs/pre_reconstruction/verification.json'
    verification=read_json(verification_path) if verification_path.exists() else None
    runtime_peak=max([r['peak_reserved_gib'] for r in verification['anonymous_runtime_checks'].values()]) if verification else None
    payload=dict(generated=datetime.now(timezone.utc).isoformat(),cases=cases,
        baseline=base,summary=summary,teacher=teacher,diagnostics=diagnostics,paired=paired,
        forecast_comparison=forecast_comparison,historical_heads=historical_heads,
        segmentation_diagnostics=read_json(ROOT/'runs/pre_reconstruction/diagnostics/mask_diagnostics.json'),
        verification=verification,
        fusion_comparison_audit=read_json(ROOT/'runs/pre_reconstruction/fusion_comparison_audit.json'),
        paired_modes=paired_modes,
        paired_uncertainty=read_json(uncertainty_path) if uncertainty_path.exists() else None,
        prompt_sensitivity=read_json(sensitivity_path) if sensitivity_path.exists() else None,
        runtime_peak_gib=runtime_peak,
        resource=read_json(resource_path) if resource_path.exists() else None,
        official=read_json(ROOT/'weights/sam3.1/provenance.json'),
        sam_test_completed=sum(c['masks'] is not None for c in cases),
        fixed_forecast=read_json(ROOT/'runs/finetune_dinov3/transformer_seed42/test_predictions.json'))
    (out/'data.js').write_text('window.RESEARCH_DATA='+json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';',encoding='utf-8')
    html=(out/'index.html').read_text(encoding='utf-8')
    for asset in ('style.css','data.js','frames.js','app.js'):
        version=hashlib.sha256((out/asset).read_bytes()).hexdigest()[:12]
        html=html.replace('"'+asset+'"','"'+asset+'?v='+version+'"')
    (out/'index.html').write_text(html,encoding='utf-8')
    save_json(out/'build_manifest.json',dict(manifest=m['fingerprint'],test_images=len(cases),
              sam_test_completed=payload['sam_test_completed'],paired_complete=paired is not None,generated=payload['generated']))
    print('Dashboard built:',out,flush=True)


if __name__=='__main__':main()

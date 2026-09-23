"""Check standalone, annotation-free inference against cached pipeline evaluation."""
import argparse
import subprocess
import sys
import numpy as np
from .common import ROOT, manifest, read_json, save_json


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--forecast-dir',default='runs/forecast_dinov3')
    ap.add_argument('--output-dir',default='runs/inference_dinov3')
    ap.add_argument('--head',default=None)
    ap.add_argument('--pipeline-dir',default=None)
    ap.add_argument('--detector',default='runs/detection/yolo26n_baseline/weights/best.pt')
    ap.add_argument('--detections-config',default='artifacts/detections.json')
    args=ap.parse_args()
    modes=('current','mean','transformer')
    if args.head:
        head=ROOT/args.head;selected='explicit checkpoint selected by validation AP'
    else:
        reports={m:read_json(ROOT/args.forecast_dir/f'{m}_seed42/results.json') for m in modes}
        selected=max(modes,key=lambda m:reports[m]['metrics']['val']['average_precision'])
        head=ROOT/args.forecast_dir/f'{selected}_seed42/best.pt'
    pipeline=read_json((ROOT/args.pipeline_dir if args.pipeline_dir else head.parent)/'pipeline_results.json')
    # Choose a nonempty example using detector output only, never its class.
    samples=[s for s in manifest()['samples'] if s['split']=='test']
    sample=next(s for s in samples if any(p['sample_id']==s['id'] for p in pipeline['predictions']))
    out=ROOT/args.output_dir
    subprocess.run([sys.executable,'-X','utf8','-m','baseline.infer','--sequence',sample['sequence'],
        '--head',str(head),'--output',str(out/'prediction.json'),'--detector',args.detector,
        '--detections-config',args.detections_config],cwd=ROOT,check=True)
    actual=read_json(out/'prediction.json')['predictions']
    expected=[p for p in pipeline['predictions'] if p['sample_id']==sample['id']]
    assert len(actual)==len(expected)>0
    box_error=max(float(np.max(np.abs(np.array(p['box_xyxy'])-e['box']))) for p,e in zip(actual,expected))
    probability_error=max(abs(p['exceed_td_probability']-e['probability']) for p,e in zip(actual,expected))
    assert box_error<.05 and probability_error<.01,(box_error,probability_error)
    result=dict(passed=True,sample=sample['id'],selected_by_validation_AP=selected,detections=len(actual),
        max_box_difference_pixels=box_error,max_probability_difference=probability_error,
        explanation='Standalone inference loads only sequence and models; manifest used externally to choose verification sample.')
    save_json(out/'verification.json',result);print(result,flush=True)


if __name__=='__main__':main()

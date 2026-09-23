"""Evaluate YOLOE and keep the existing detector/forecaster results intact."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--from-stage',type=int,default=0);args=ap.parse_args()
    detector='runs/detection/yoloe26s_baseline/weights/best.pt'
    assert (ROOT/detector).exists()
    detections='artifacts/yoloe/detections.json'
    old=json.loads((ROOT/'artifacts/dinov3/features_oracle_metadata.json').read_text(encoding='utf-8'))
    variants={
        'frozen_dinov3':('runs/forecast_dinov3/transformer_seed42/best.pt',old['signature']['model']),
        'finetuned_dinov3':('runs/finetune_dinov3/transformer_seed42/best.pt',str(ROOT/'runs/finetune_dinov3/transformer_seed42/backbone')),
    }
    stages=[['baseline.predict_detector','--weights',detector,'--data','artifacts/yoloe/dataset.yaml',
        '--output',detections,'--metrics-dir','artifacts/yoloe','--eval-project','runs/detection_eval_yoloe']]
    for name,(head,model) in variants.items():
        cache=f'artifacts/yoloe/{name}';out=f'runs/yoloe_pipeline/{name}'
        stages += [
            ['baseline.features','--kind','detections','--model',model,'--cache-dir',cache,'--detections',detections],
            ['baseline.evaluate_pipeline','--head',head,'--cache-dir',cache,'--detections',detections,'--output-dir',out],
            ['baseline.verify_inference','--head',head,'--pipeline-dir',out,'--detector',detector,
             '--detections-config',detections,'--output-dir',f'runs/inference_yoloe/{name}'],
        ]
    stages += [['baseline.report_yoloe']]
    logs=ROOT/'runs/logs_yoloe';logs.mkdir(exist_ok=True,parents=True)
    for i,stage in enumerate(stages):
        if i<args.from_stage:continue
        print('STAGE',i,stage,flush=True)
        with (logs/f'eval_{i:02d}_{stage[0]}.log').open('w',encoding='utf-8') as log:
            p=subprocess.run([sys.executable,'-X','utf8','-u','-m',*stage],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        (logs/'eval_status.json').write_text(json.dumps(dict(stage=i,command=stage,exit_code=p.returncode)),encoding='utf-8')
        if p.returncode:raise SystemExit(p.returncode)


if __name__=='__main__':main()

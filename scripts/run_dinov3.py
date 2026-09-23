"""Run the DINOv3 comparison without replacing DINOv2 artifacts or retraining YOLO."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--from-stage',type=int,default=0)
    args=ap.parse_args()
    model=str(Path(args.model).resolve())
    cache='artifacts/dinov3';output='runs/forecast_dinov3'
    stages=[['unittest','discover','-s','tests','-v']]
    stages += [['baseline.features','--kind',kind,'--model',model,'--cache-dir',cache]
               for kind in ('oracle','detections','perturb')]
    stages += [['baseline.forecast','--mode',mode,'--cache-dir',cache,'--output-dir',output]
               for mode in ('current','mean','transformer')]
    stages += [['baseline.evaluate_pipeline','--head',f'{output}/{mode}_seed42/best.pt','--cache-dir',cache]
               for mode in ('current','mean','transformer')]
    stages += [['baseline.compare_backbones'],['baseline.verify_inference'],['baseline.compare_backbones']]
    logs=ROOT/'runs/logs_dinov3';logs.mkdir(parents=True,exist_ok=True)
    for i,stage in enumerate(stages):
        if i<args.from_stage:continue
        status=dict(stage=i,command=stage,status='running',started_at=time.time())
        (logs/'status.json').write_text(json.dumps(status),encoding='utf-8')
        print(f'STAGE {i}: {stage}',flush=True)
        with (logs/f'{i:02d}_{stage[0]}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-X','utf8','-u','-m',*stage],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        status.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,finished_at=time.time())
        (logs/'status.json').write_text(json.dumps(status),encoding='utf-8')
        if result.returncode:raise SystemExit(result.returncode)
        print(f'COMPLETED {i}',flush=True)


if __name__=='__main__':main()

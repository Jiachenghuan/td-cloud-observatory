"""Run the initial baseline sequentially on one GPU; preserve per-stage logs and status."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--from-stage',type=int,default=0);args=ap.parse_args()
    stages=[
        ['baseline.environment'],
        ['baseline.prepare'],
        ['unittest','discover','-s','tests','-v'],
        ['baseline.train_detector','--epochs','30','--batch','8'],
        ['baseline.predict_detector','--weights','runs/detection/yolo26n_baseline/weights/best.pt'],
        ['baseline.features','--kind','oracle'],
        ['baseline.forecast','--mode','current'],
        ['baseline.forecast','--mode','mean'],
        ['baseline.forecast','--mode','transformer'],
        ['baseline.features','--kind','detections'],
        ['baseline.features','--kind','perturb'],
        ['baseline.evaluate_pipeline','--head','runs/forecast/transformer_seed42/best.pt'],
        ['baseline.evaluate_pipeline','--head','runs/forecast/mean_seed42/best.pt'],
        ['baseline.evaluate_pipeline','--head','runs/forecast/current_seed42/best.pt'],
        ['baseline.report'],
    ]
    logs=ROOT/'runs/logs';logs.mkdir(parents=True,exist_ok=True)
    for i,stage in enumerate(stages):
        if i<args.from_stage:continue
        command=[sys.executable,'-X','utf8','-u','-m',*stage]
        status=dict(stage=i,command=stage,status='running',started_at=time.time())
        (logs/'status.json').write_text(json.dumps(status),encoding='utf-8')
        print(f'STAGE {i}: {stage}',flush=True)
        with (logs/f'{i:02d}_{stage[0]}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        status.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,finished_at=time.time())
        (logs/'status.json').write_text(json.dumps(status),encoding='utf-8')
        if result.returncode:raise SystemExit(result.returncode)
        print(f'COMPLETED {i}',flush=True)


if __name__=='__main__':main()

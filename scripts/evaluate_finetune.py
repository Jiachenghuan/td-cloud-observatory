"""Evaluate the selected fine-tuned checkpoint after training has completed."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--from-stage',type=int,default=0);args=ap.parse_args()
    out='runs/finetune_dinov3/transformer_seed42'
    assert (ROOT/out/'best.pt').exists(),'Run baseline.finetune to completion first'
    cache='artifacts/dinov3_finetune'
    stages=[['baseline.audit_finetune']]
    stages += [['baseline.features','--kind',k,'--model',str(ROOT/out/'backbone'),'--cache-dir',cache]
        for k in ('oracle','detections','perturb')]
    stages += [['baseline.evaluate_pipeline','--head',f'{out}/best.pt','--cache-dir',cache],
        ['baseline.verify_inference','--head',f'{out}/best.pt','--output-dir','runs/inference_finetune'],
        ['baseline.report_finetune']]
    logs=ROOT/'runs/logs_finetune';logs.mkdir(exist_ok=True,parents=True)
    for i,stage in enumerate(stages):
        if i<args.from_stage:continue
        print('STAGE',i,stage,flush=True)
        with (logs/f'{i:02d}_{stage[0]}.log').open('w',encoding='utf-8') as log:
            p=subprocess.run([sys.executable,'-X','utf8','-u','-m',*stage],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        (logs/'status.json').write_text(json.dumps(dict(stage=i,command=stage,exit_code=p.returncode)),encoding='utf-8')
        if p.returncode:raise SystemExit(p.returncode)


if __name__=='__main__':main()

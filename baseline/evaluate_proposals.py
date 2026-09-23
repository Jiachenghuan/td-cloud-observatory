"""Evaluate the frozen five-proposal recipe through its actual standalone runtime."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from .common import ROOT,manifest,read_json,save_json,seed_all,fingerprint
from .proposal_detector import ProposalDetector,file_sha256
from .proposals import evaluate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['val','test'],required=True)
    ap.add_argument('--recipe',default='runs/top5_detection/locked_recipe.json')
    ap.add_argument('--output-dir',default='runs/top5_detection')
    args=ap.parse_args();seed_all(42)
    m=manifest();recipe_path=ROOT/args.recipe;recipe=read_json(recipe_path);out=ROOT/args.output_dir
    result_path=out/f'{args.split}_evaluation.json'
    if result_path.exists():raise FileExistsError(result_path)
    if recipe['manifest']!=m['fingerprint']:raise ValueError('Dataset fingerprint mismatch')
    if args.split=='test' and not recipe.get('locked_at_utc'):raise ValueError('Test requires a prelocked recipe')
    detector=ProposalDetector(recipe)
    samples=[s for s in m['samples'] if s['split']==args.split]
    targets=[t for t in m['targets'] if t['split']==args.split]
    pred={};durations=[];torch.cuda.reset_peak_memory_stats()
    for s in samples:
        a=np.load(ROOT/s['sequence'],allow_pickle=False)
        torch.cuda.synchronize();start=time.perf_counter()
        pred[s['id']]=detector.predict(a)
        torch.cuda.synchronize();durations.append(time.perf_counter()-start)
    assert max(map(len,pred.values()))<=5
    metrics={f'top{k}':evaluate(pred,samples,targets,k=k) for k in [1,3,5]}
    result=dict(split=args.split,recipe_sha256=file_sha256(recipe_path),manifest=m['fingerprint'],
        predictions=pred,metrics=metrics,max_output_boxes=max(map(len,pred.values())),
        seconds_per_image_mean=float(np.mean(durations)),seconds_per_image_median=float(np.median(durations)),
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        events=len({e for s in samples for e in s['events']}),
        limitations='All scenes contain targets. Unmatched proposals include unlabeled cloud systems; empty-scene false alarms are unmeasured.')
    save_json(result_path,result)
    print({k:v for k,v in result.items() if k not in ('predictions','metrics')})
    print({k:v for k,v in metrics['top5'].items() if k!='details'})


if __name__=='__main__':main()

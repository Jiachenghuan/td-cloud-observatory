"""Resumable real SAM 3.1 masks. Original annotations are never modified.

Prepare jobs with the main environment, run them with the isolated SAM runtime.
Training uses clean oracle crops and genuinely held-out OOF detections; validation
and test detections remain the previously locked YOLOE Top-5 proposals.
"""
import argparse
from collections import defaultdict
import hashlib
import time

import numpy as np

from .common import ROOT, read_json, save_json, manifest, fingerprint
from .sam31_adapter import Sam31Segmenter, region_features

OUT = ROOT / 'artifacts/pre_reconstruction/sam31_v1'


def prepare():
    import torch
    m = manifest()
    samples = {s['id']: s for s in m['samples']}
    sources = {
        'yoloe': 'artifacts/pre_reconstruction/features_yoloe.pt',
        'oracle': 'artifacts/dinov3/features_oracle.pt',
        'oof': 'artifacts/pre_reconstruction/features_oof_bounded.pt',
    }
    jobs = []
    for source, path in sources.items():
        cache = torch.load(ROOT/path, map_location='cpu', weights_only=False)
        groups = defaultdict(list)
        for index, r in enumerate(cache['records']):
            if source == 'oracle' and r['variant'] != 'clean':
                continue
            if source == 'oof' and not r['matched']:
                continue
            groups[r['sample_id']].append(dict(record_index=index, record_id=r['id'], box=r['box'],
                                              score=r.get('score', 1.)))
        for sid, proposals in groups.items():
            job = dict(source=source, sample_id=sid, split=samples[sid]['split'],
                       sequence=samples[sid]['sequence'], proposals=proposals, feature_cache=path)
            job['key'] = source+'_'+hashlib.sha256(sid.encode()).hexdigest()[:16]
            jobs.append(job)
    plan = dict(manifest=m['fingerprint'], model='facebook/sam3.1',
                checkpoint_sha256='0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6',
                mode='tracking', prompt='Candidate box at T, labels 2/3; propagate backward over observed history',
                max_proposals=5, truth_reconstruction=False,
                note='Oracle prompts only for training and controlled evaluation. Deployment prompts use detections.', jobs=jobs)
    plan['signature'] = fingerprint(plan)
    path = OUT/'jobs.json'
    if path.exists() and read_json(path)['signature'] != plan['signature']:
        raise ValueError('Existing mask job plan differs; use a new experiment directory')
    save_json(path, plan)
    print('Prepared', len(jobs), 'sequences', sum(len(j['proposals']) for j in jobs), 'candidate histories', flush=True)


def run(source=None, split=None, limit=None):
    plan = read_json(OUT/'jobs.json')
    jobs = [j for j in plan['jobs'] if (source is None or j['source'] == source) and (split is None or j['split'] == split)]
    if limit:
        jobs = jobs[:limit]
    engine = None
    start = time.time()
    for index, job in enumerate(jobs):
        folder = OUT/job['source']/job['key']
        status_path = folder/'status.json'
        if status_path.exists():
            status = read_json(status_path)
            if status.get('job_signature') != fingerprint(job) or status.get('plan_signature') != plan['signature']:
                raise ValueError('Stale segmentation cache')
            if not (folder/'masks.npz').is_file():
                raise ValueError('Completed mask file missing')
            continue
        if engine is None:
            engine = Sam31Segmenter(ROOT/'weights/sam3.1/sam3.1_multiplex.pt')
            if engine.sha256 != plan['checkpoint_sha256']:
                raise ValueError('SAM checkpoint changed')
        sequence = np.load(ROOT/job['sequence'], allow_pickle=False)
        # Some original fixed-size GT boxes cross the image edge. Only the SAM
        # prompt is clipped to visible pixels; stored GT and DINO crop centers
        # remain unchanged. Detector boxes are already within image boundaries.
        visible_proposals = [dict(p, box=np.clip(p['box'], 0, 640).tolist()) for p in job['proposals']]
        masks, metadata = engine.segment(sequence, visible_proposals, plan['mode'])
        metadata['effective_prompt_boxes'] = [p['box'] for p in visible_proposals]
        metadata['prompt_clipping'] = 'Clip to visible image for SAM only; original annotations unchanged'
        folder.mkdir(parents=True, exist_ok=True)
        # Status is written only after masks are completely committed.
        temporary = folder/'masks.partial.npz'
        np.savez_compressed(temporary, masks=masks, region_features=region_features(sequence, masks))
        temporary.replace(folder/'masks.npz')
        save_json(status_path, dict(job_signature=fingerprint(job), plan_signature=plan['signature'],
                                   actual_segmentation_verified=True, source=job['source'], split=job['split'],
                                   sample_id=job['sample_id'], **metadata))
        print(f"COMPLETE {index+1}/{len(jobs)} {job['source']} {job['split']} {job['key']} "
              f"{metadata['seconds']:.2f}s {metadata['peak_reserved_gib']:.2f}GiB total={time.time()-start:.0f}s", flush=True)
    print('All requested SAM jobs completed', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--source', choices=['oracle', 'oof', 'yoloe'])
    p.add_argument('--split', choices=['train', 'val', 'test'])
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if a.prepare:
        prepare()
    else:
        run(a.source, a.split, a.limit)


if __name__ == '__main__':
    main()

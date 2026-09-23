"""Frozen DINOv3 features for genuine OOF and held-out Top-5 crops."""
import argparse
from collections import defaultdict
import gc
import time

import numpy as np
import torch

from .common import ROOT, manifest, read_json, save_json, match_predictions, iou, seed_all, fingerprint
from .features import Encoder, crop_sequence
from .proposal_detector import file_sha256


def source_records(profile, m, split, name):
    targets = defaultdict(list)
    for t in m['targets']:
        if t['split'] == split:
            targets[t['sample_id']].append(t)
    ids = [s['id'] for s in m['samples'] if s['split'] == split]
    if set(ids) != set(profile['predictions']):
        raise ValueError(f'Wrong image set for {name}/{split}')
    records = []
    for sid in ids:
        ps = profile['predictions'][sid]
        if len(ps) > 5:
            raise ValueError('Top-5 budget exceeded')
        matches, _ = match_predictions(ps, targets[sid], .5)
        for rank, (p, target) in enumerate(matches):
            best_iou = max((iou(p['box'], t['box']) for t in targets[sid]), default=0.)
            records.append(dict(id=f'{name}:{sid}:{rank}', sample_id=sid, split=split,
                                variant='oof_detected' if split == 'train' else 'detected',
                                detector=name, box=p['box'], score=p['score'], rank=rank,
                                label=target['label'] if target else -1,
                                target_id=target['id'] if target else None,
                                storm_id=target['storm_id'] if target else None,
                                max_iou=best_iou, matched=target is not None))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=['oof', 'oof_bounded', 'yoloe', 'fusion', 'all'], default='all')
    parser.add_argument('--backbone', choices=['frozen', 'finetuned'], default='frozen')
    args = parser.parse_args()
    seed_all(42)
    m = manifest()
    sm = {s['id']: s for s in m['samples']}
    base_meta = read_json(ROOT / ('artifacts/dinov3/features_oracle_metadata.json' if args.backbone == 'frozen'
                                 else 'artifacts/dinov3_finetune/features_oracle_metadata.json'))
    original = base_meta['signature']
    sources = {
        'oof': [('train', 'runs/pre_reconstruction/oof/predictions.json')],
        'oof_bounded': [('train', 'runs/pre_reconstruction/oof/predictions_bounded.json')],
        'yoloe': [(s, f'runs/yoloe_top5/{s}_evaluation.json') for s in ('val', 'test')],
        'fusion': [(s, f'runs/top5_detection/{s}_evaluation.json') for s in ('val', 'test')],
    }
    requested = ['oof_bounded', 'yoloe', 'fusion'] if args.source == 'all' else [args.source]
    encoder = None
    outdir = ROOT / 'artifacts/pre_reconstruction'
    if args.backbone == 'finetuned':
        outdir = outdir / 'finetuned'
    outdir.mkdir(parents=True, exist_ok=True)
    for name in requested:
        out = outdir / f'features_{name}.pt'
        provenance = {path: file_sha256(ROOT / path) for _, path in sources[name]}
        signature = dict(base=original, source=name, source_files=provenance, max_proposals=5)
        if out.exists():
            old = read_json(out.with_suffix('.json'))
            if old['signature'] != signature:
                raise ValueError(f'Cache signature changed: {out}')
            continue
        records = []
        for split, path in sources[name]:
            profile = read_json(ROOT / path)
            assert profile['manifest'] == m['fingerprint']
            records += source_records(profile, m, split, name)
        if encoder is None:
            encoder = Encoder(original['model'], original['size'])
            assert encoder.hashes == original['model_files_sha256']
        start = time.time()
        torch.cuda.reset_peak_memory_stats()
        all_features, loaded, sequence = [], None, None
        for index, r in enumerate(records):
            if loaded != r['sample_id']:
                loaded = r['sample_id']
                sequence = np.load(ROOT / sm[loaded]['sequence'], mmap_mode='r', allow_pickle=False)
            b = r['box']
            crops = crop_sequence(sequence, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                  original['crop_size'], original['size'])
            all_features.append(encoder.encode(crops).half())
            if (index + 1) % 250 == 0 or index + 1 == len(records):
                print(name, index + 1, '/', len(records), f'{time.time()-start:.1f}s', flush=True)
        features = torch.stack(all_features)
        torch.save(dict(features=features, records=records, signature=signature,
                        model_commit=encoder.commit), out)
        save_json(out.with_suffix('.json'), dict(signature=signature, shape=list(features.shape),
                  model_commit=encoder.commit, records=len(records), matched=sum(r['matched'] for r in records),
                  seconds=time.time() - start, peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  cache_sha256=file_sha256(out)))
        del features, all_features
        gc.collect()


if __name__ == '__main__':
    main()

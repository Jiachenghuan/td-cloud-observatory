"""Train-only, event/time-connected OOF detections for downstream crop training."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import gc
import subprocess
import sys
import time

import torch

from .common import ROOT, ART, manifest, save_json, read_json, seed_all
from .train_yoloe import LocalYOLOEPETrainer, YOLOE
from .proposal_detector import file_sha256


def connected_groups(samples, targets):
    """Keep co-occurring storms and overlapping hourly observation windows together."""
    parent = {s['id']: s['id'] for s in samples}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    by_event, by_hour = {}, {}
    times = defaultdict(set)
    for t in targets:
        times[t['sample_id']].add(t['time'])
    for s in samples:
        sid = s['id']
        for event in s['events']:
            if event in by_event:
                union(sid, by_event[event])
            by_event[event] = sid
        for t in times[sid]:
            now = datetime.strptime(t, '%Y%m%d%H')
            for lag in range(7):
                hour = now - timedelta(hours=lag)
                if hour in by_hour:
                    union(sid, by_hour[hour])
                by_hour[hour] = sid
    groups = defaultdict(list)
    for s in samples:
        groups[find(s['id'])].append(s['id'])
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def build_folds(m):
    samples = [s for s in m['samples'] if s['split'] == 'train']
    targets = [t for t in m['targets'] if t['split'] == 'train']
    groups = connected_groups(samples, targets)
    if len(groups) < 9:
        raise ValueError('Too few independent groups for three-fold OOF')
    bins = [[], [], []]
    counts = [0, 0, 0]
    for g in groups:
        index = min(range(3), key=lambda i: (counts[i], i))
        bins[index].append(g)
        counts[index] += len(g)
    folds = []
    for fold in range(3):
        held = [sid for g in bins[fold] for sid in g]
        rest = [g for i, gs in enumerate(bins) if i != fold for g in gs]
        # Each held-out fold is excluded from checkpoint selection as well as gradients.
        rest = sorted(rest, key=lambda g: g[0])
        valid_groups = rest[::5]
        train_groups = [g for i, g in enumerate(rest) if i % 5]
        valid = [sid for g in valid_groups for sid in g]
        train = [sid for g in train_groups for sid in g]
        assert not (set(train) & set(valid) or set(train) & set(held) or set(valid) & set(held))
        sm = {s['id']: s for s in samples}
        event_sets = [{e for sid in ids for e in sm[sid]['events']} for ids in (train, valid, held)]
        assert not (event_sets[0] & event_sets[1] or event_sets[0] & event_sets[2] or event_sets[1] & event_sets[2])
        folds.append(dict(fold=fold, train=train, internal_val=valid, holdout=held,
                          event_counts=list(map(len, event_sets))))
    return dict(manifest=m['fingerprint'], grouping='connected storms + overlapping T..T-6h timestamps',
                groups=len(groups), group_sizes=[len(g) for g in groups], folds=folds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--fold', type=int, choices=[0, 1, 2], default=None)
    parser.add_argument('--bounded-predict-only', action='store_true')
    args = parser.parse_args()
    m = manifest()
    out = ROOT / 'runs/pre_reconstruction/oof'
    out.mkdir(parents=True, exist_ok=True)
    profile = build_folds(m)
    profile['epochs'] = args.epochs
    plan = out / 'folds.json'
    if plan.exists() and read_json(plan) != profile:
        raise ValueError('OOF plan changed; use a separate experiment directory')
    save_json(plan, profile)
    sm = {s['id']: s for s in m['samples']}
    if args.bounded_predict_only:
        from ultralytics import YOLO
        final = out / 'predictions_bounded.json'
        if final.exists():
            raise FileExistsError(final)
        merged, resources = {}, []
        for fold in profile['folds']:
            checkpoint = out / f"fold{fold['fold']}/train/weights/best.pt"
            seed_all(42 + fold['fold'])
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = YOLO(checkpoint)
            start = time.time()
            ids = fold['holdout']
            for offset in range(0, len(ids), 8):
                batch_ids = ids[offset:offset+8]
                outputs = model.predict([str(ROOT/sm[sid]['image']) for sid in batch_ids],
                          imgsz=640, conf=.001, iou=.5, max_det=5, device=0, verbose=False)
                for sid, prediction in zip(batch_ids, outputs):
                    merged[sid] = [dict(box=b, score=float(p)) for b,p in
                                   zip(prediction.boxes.xyxy.cpu().tolist(), prediction.boxes.conf.cpu().tolist())]
                del outputs, prediction
            resources.append(dict(fold=fold['fold'], seconds=time.time()-start,
                             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                             weights_sha256=file_sha256(checkpoint)))
            print(resources[-1], flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        assert set(merged) == {s['id'] for s in m['samples'] if s['split'] == 'train'}
        save_json(final, dict(manifest=m['fingerprint'], predictions=merged, resources=resources,
                  max_proposals=5, explicit_inference_batch=8, split='train', kind='event_and_time_disjoint_oof',
                  note='Explicit chunking: Ultralytics lists bypass its batch argument. Reuses identical trained fold checkpoints.'))
        return
    for f in profile['folds']:
        base = out / f"fold{f['fold']}"
        base.mkdir(exist_ok=True)
        for name in ('train', 'internal_val', 'holdout'):
            paths = [str((ART / 'yolo/images' / sid).resolve()).replace('\\', '/') for sid in f[name]]
            (base / f'{name}.txt').write_text('\n'.join(paths) + '\n', encoding='utf-8')
        save_json(base / 'dataset.yaml', dict(path=str(ROOT), train=str(base / 'train.txt'),
                  val=str(base / 'internal_val.txt'), names={'0': 'tropical depression'}))
        print('fold', f['fold'], {k: len(f[k]) for k in ('train', 'internal_val', 'holdout')}, flush=True)
    if args.prepare_only:
        return
    # Separate processes release trainer CUDA allocations fully between folds.
    # This is especially useful under Windows WDDM with a 12GB GPU.
    if args.fold is None:
        for f in profile['folds']:
            subprocess.run([sys.executable, '-u', '-m', 'baseline.oof_detection', '--epochs', str(args.epochs),
                            '--fold', str(f['fold'])], cwd=ROOT, check=True)
    for f in [f for f in profile['folds'] if f['fold'] == args.fold]:
        fold = f['fold']
        base = out / f'fold{fold}'
        result_path = base / 'predictions.json'
        if result_path.exists():
            assert read_json(result_path)['manifest'] == m['fingerprint']
            continue
        checkpoint = base / 'train/weights/best.pt'
        seed_all(42 + fold)
        start = time.time()
        torch.cuda.reset_peak_memory_stats()
        if not checkpoint.exists():
            model = YOLOE('yoloe-26s.yaml', task='detect').load(str(ROOT / 'weights/yoloe/yoloe-26s-seg.pt'))
            model.train(trainer=LocalYOLOEPETrainer, data=str(base / 'dataset.yaml'), epochs=args.epochs,
                        imgsz=640, batch=8, device=0, workers=0, amp=True, optimizer='AdamW',
                        lr0=.0003, lrf=.1, weight_decay=.0005, nbs=16, warmup_epochs=2,
                        patience=6, seed=42 + fold, deterministic=True, hsv_h=0., hsv_s=0., hsv_v=.05,
                        degrees=0., translate=.05, scale=.15, fliplr=0., flipud=0., mosaic=0.,
                        mixup=0., copy_paste=0., erasing=0., project=str(base), name='train',
                        exist_ok=False, plots=False, save=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        from ultralytics import YOLO
        model = YOLO(checkpoint)
        ids = f['holdout']
        predictions = {}
        for offset in range(0, len(ids), 8):
            batch_ids = ids[offset:offset+8]
            outputs = model.predict([str(ROOT / sm[sid]['image']) for sid in batch_ids],
                                    imgsz=640, conf=.001, iou=.5, max_det=5, device=0, verbose=False)
            for sid, result in zip(batch_ids, outputs):
                predictions[sid] = [dict(box=b, score=float(p)) for b, p in
                                   zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist())]
            del outputs, result
        assert set(predictions) == set(ids)
        save_json(result_path, dict(manifest=m['fingerprint'], fold=fold, predictions=predictions,
                  weights=str(checkpoint.relative_to(ROOT)), weights_sha256=file_sha256(checkpoint),
                  seconds=time.time() - start, peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  policy='Holdout events excluded from both training and checkpoint selection; original labels unchanged.'))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if args.fold is not None:
        return
    merged = {}
    for f in profile['folds']:
        r = read_json(out / f"fold{f['fold']}/predictions.json")
        assert not set(merged) & set(r['predictions'])
        merged.update(r['predictions'])
    assert set(merged) == {s['id'] for s in m['samples'] if s['split'] == 'train'}
    save_json(out / 'predictions.json', dict(manifest=m['fingerprint'], predictions=merged,
              folds_sha256=file_sha256(plan), max_proposals=5, split='train', kind='event_and_time_disjoint_oof'))
    print('Complete: OOF predictions for', len(merged), 'training images', flush=True)


if __name__ == '__main__':
    main()

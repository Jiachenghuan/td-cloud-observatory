"""Audit raw data; build a target manifest and derived YOLO dataset without editing raw files."""
import csv
import hashlib
import os
import re
import shutil
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from .common import ROOT, ART, SPLITS, save_json, read_json, fingerprint, xywh_to_xyxy


def main():
    ir = ROOT / 'data/single_frame/ir'
    source = ir / 'ir_two_class_labels'
    with (source / 'two_class_target_manifest.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['split'], r['image_name'])].append(r)
    samples, targets, audit = [], [], {'splits': {}, 'warnings': []}
    event_sets, hashes, image_keys = {}, {}, set()
    for split in SPLITS:
        original = read_json(ir / split / 'labels/TD_bbox/coco' / f'instances_{split}.json')
        binary = read_json(source / split / 'labels/TD_bbox/coco' / f'instances_{split}.json')
        assert {c['id']: c['name'] for c in binary['categories']} == {1: 'not_exceed_td', 2: 'exceed_td'}
        ann = defaultdict(list)
        ba = defaultdict(list)
        for a in original['annotations']:
            ann[a['image_id']].append(a)
        for a in binary['annotations']:
            ba[a['image_id']].append(a)
        bim = {x['id']: x for x in binary['images']}
        events, classes = set(), Counter()
        zero, frame_errors, max_png_error, clipped_boxes = 0, 0, 0., 0
        for im in sorted(original['images'], key=lambda x: x['id']):
            name = im['file_name']
            key = f'{split}/{name}'
            image_keys.add((split, name))
            assert bim[im['id']]['file_name'] == name
            image = ir / split / 'images' / name
            sequence = ROOT / 'data/Multiple_frames_6h' / split / 'images' / (image.stem + '.npy')
            assert image.is_file() and sequence.is_file(), key
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes and hashes[digest].split('/')[0] != split:
                raise ValueError(f'Cross-split image duplicate: {key}, {hashes[digest]}')
            hashes[digest] = key
            seq = np.load(sequence, mmap_mode='r', allow_pickle=False)
            with sequence.open('rb') as sf:
                sequence_digest = hashlib.file_digest(sf, 'sha256').hexdigest()
            assert seq.shape == (7, 640, 640) and seq.dtype == np.float32
            assert np.isfinite(seq).all() and seq.min() >= 0 and seq.max() <= 1
            png = np.asarray(Image.open(image), dtype=np.float32) / 255
            error = float(np.abs(png - seq[0]).max())
            max_png_error = max(max_png_error, error)
            frame_errors += int(error > 1.01 / 255)
            entries = sorted(grouped[(split, name)], key=lambda r: int(r['target_index']))
            aa = sorted(ann[im['id']], key=lambda a: a['id'])
            bb = sorted(ba[im['id']], key=lambda a: a['id'])
            assert len(aa) == len(entries) == len(bb)
            zero += int(not aa)
            sample_events = re.findall(r'NWP\d{4}', name)
            events.update(sample_events)
            sample = dict(id=key, split=split, image=str(image.relative_to(ROOT)), sequence=str(sequence.relative_to(ROOT)),
                          image_sha256=digest, sequence_sha256=sequence_digest, events=sample_events, target_ids=[])
            yolo_lines = []
            for index, (a, b, r) in enumerate(zip(aa, bb, entries)):
                assert int(r['target_index']) == index
                # Binary annotations were regenerated through rounded YOLO coordinates.
                assert np.allclose(a['bbox'], b['bbox'], atol=.001, rtol=0)
                label = int(r['class_id'])
                assert label in (0, 1) and b['category_id'] == label + 1
                assert r['class_name'] == ('exceed_td' if label else 'not_exceed_td')
                assert r['tc_code'] in sample_events
                assert r['track_status'] == 'found' and r['steps_found'] == r['steps_checked'] == '5'
                raw_box = xywh_to_xyxy(a['bbox'])
                box = np.clip(raw_box, 0, 640).tolist()
                clipped_boxes += int(box != raw_box)
                assert 0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 640
                tid = f'{key}#{index}'
                targets.append(dict(id=tid, sample_id=key, split=split, storm_id=r['tc_code'], time=r['time'],
                                    box=box, raw_box=raw_box, label=label, class_name=r['class_name']))
                sample['target_ids'].append(tid)
                classes[label] += 1
                x, y = box[:2]
                w, h = box[2]-x, box[3]-y
                yolo_lines.append(f'0 {(x+w/2)/640:.9f} {(y+h/2)/640:.9f} {w/640:.9f} {h/640:.9f}')
            samples.append(sample)
            dest = ART / 'yolo/images' / split / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                try:
                    os.link(image, dest)
                except OSError:
                    shutil.copy2(image, dest)
            label_file = ART / 'yolo/labels' / split / (image.stem + '.txt')
            label_file.parent.mkdir(parents=True, exist_ok=True)
            label_file.write_text('\n'.join(yolo_lines) + '\n', encoding='utf-8')
        event_sets[split] = events
        assert frame_errors == 0, 'PNG and T frame disagree beyond PNG quantization.'
        audit['splits'][split] = dict(images=len(original['images']), targets=sum(classes.values()), events=len(events),
                                      classes=dict(classes), zero_target_images=zero, max_png_T_error=max_png_error,
                                      clipped_boxes=clipped_boxes)
    assert set(grouped) == image_keys
    for a, b in [('train','val'), ('train','test'), ('val','test')]:
        overlap = event_sets[a] & event_sets[b]
        assert not overlap, (a,b,overlap)
    audit['warnings'] = ['All provided images contain annotated targets; no-target full-scene false alarm evaluation is unavailable.',
                          'Masks are unavailable. This run is baseline A without segmentation.',
                          'Initial forecasting uses training GT crops with jitter, not event-wise out-of-fold detector crops.',
                          'NWP filename event IDs and exact PNG hashes checked. Full historical-image cross-split overlap audit is not yet implemented.',
                          '24h labels are consistency-checked against supplied COCO/manifest; independent best-track reconstruction remains pending.']
    obj = dict(version=1, samples=samples, targets=targets, chronology='NPY [T,T-1,...T-6]; model reverses to chronological order',
               forecast_task='provided 24h exceed_td binary label', audit=audit)
    obj['fingerprint'] = fingerprint(obj)
    save_json(ART / 'manifest.json', obj)
    save_json(ART / 'data_audit.json', audit)
    import json
    # JSON is a YAML subset; quoting protects Windows paths and non-ASCII names.
    (ART / 'yolo/dataset.yaml').write_text(json.dumps(dict(path=(ART/'yolo').as_posix(), train='images/train', val='images/val', test='images/test', names={0:'TD'}),ensure_ascii=False,indent=2), encoding='utf-8')
    print(audit, flush=True)


if __name__ == '__main__':
    main()

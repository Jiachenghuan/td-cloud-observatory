"""Independent metric check with official pycocotools, isolated optional install.

.venv/Scripts/python.exe -m pip install --target .cache/teacher_eval --no-deps pycocotools==2.0.11
.venv/Scripts/python.exe scripts/verify_teacher_coco.py
"""
import contextlib
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.cache/teacher_eval'))

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from baseline.common import manifest, read_json, save_json
from baseline.teacher_comparison import IOUS, sha256


def xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def main():
    m = manifest()
    report = read_json(ROOT / 'runs/teacher_comparison/comparison.json')
    checks = []
    for name, method in report['methods'].items():
        for split, result in method['splits'].items():
            path = ROOT / result['source']
            assert sha256(path) == result['source_sha256']
            pred = read_json(path)['predictions']
            samples = [s for s in m['samples'] if s['split'] == split]
            ids = {s['id']: i + 1 for i, s in enumerate(samples)}
            gt = [t for t in m['targets'] if t['split'] == split]
            annotations = []
            for i, t in enumerate(gt):
                b = xywh(t['box'])
                annotations.append(dict(id=i + 1, image_id=ids[t['sample_id']], category_id=1,
                                        bbox=b, area=b[2] * b[3], iscrowd=0))
            detections = [dict(image_id=ids[sid], category_id=1, bbox=xywh(p['box']), score=p['score'])
                          for sid in ids for p in sorted(pred[sid], key=lambda p: p['score'], reverse=True)[:5]]
            with contextlib.redirect_stdout(io.StringIO()):
                coco = COCO()
                coco.dataset = dict(images=[dict(id=i, width=640, height=640) for i in ids.values()],
                                    annotations=annotations, categories=[dict(id=1, name='TD')], info={})
                coco.createIndex()
                dt = coco.loadRes(detections)
                evaluator = COCOeval(coco, dt, 'bbox')
                evaluator.params.iouThrs = np.array(IOUS)
                evaluator.params.maxDets = [5]
                evaluator.params.areaRng = [[0, 1e10]]
                evaluator.params.areaRngLbl = ['all']
                evaluator.evaluate()
                evaluator.accumulate()
            for k, iou in enumerate(IOUS):
                expected = result['scores'][str(iou)]
                official_ap = float(evaluator.eval['precision'][k, :, 0, 0, 0].mean())
                assert abs(official_ap - expected['ap101']) < 1e-12, (name, split, iou, official_ap, expected['ap101'])
                scores, hits = [], []
                for row in evaluator.evalImgs:
                    if row is not None:
                        assert not row['dtIgnore'][k].any()
                        scores.extend(row['dtScores'])
                        hits.extend(row['dtMatches'][k] > 0)
                scores, hits = np.array(scores), np.array(hits)
                for point in expected['curve']:
                    selected = scores >= point['threshold'] if point['threshold'] is not None else np.zeros(len(scores), dtype=bool)
                    tp = int(hits[selected].sum())
                    fp = int(selected.sum()) - tp
                    assert (tp, fp) == (point['tp'], point['fp']), (name, split, iou, point)
                checks.append(dict(method=name, split=split, iou=iou, ap101=official_ap,
                                   curve_points_verified=len(expected['curve']), passed=True))
    save_json(ROOT / 'runs/teacher_comparison/coco_verification.json',
              dict(pycocotools_version='2.0.11', all_passed=True, checks=checks,
                   comparison_sha256=sha256(ROOT / 'runs/teacher_comparison/comparison.json')))
    print(f'PASS: {len(checks)} AP values and every FROC threshold TP/FP agree with official COCO evaluation.')


if __name__ == '__main__':
    main()

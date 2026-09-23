"""Re-score frozen Top-5 detections against the supplied FROC/AP table.

No training, test-dependent model selection or changes to deployment thresholds.
FROC points use achievable global score thresholds (complete tied-score groups).
AP uses the COCO 101-recall-point precision envelope with stable score ordering.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import math

from .common import ROOT, manifest, read_json, save_json, match_predictions

IOUS = (.5, .4, .3, .2)
BUDGETS = (.25, .5, 1., 2., 4.)
TEACHER = {
    '0.5': {'recall': [.4438, .5740, .6331, .6805, .7396], 'ap': .492},
    '0.4': {'recall': [.5503, .5503, .6923, .7456, .7929], 'ap': .577},
    '0.3': {'recall': [.6036, .6864, .7396, .7988, .7988], 'ap': None},
    '0.2': {'recall': [.6272, .6982, .7633, .8225, .8698], 'ap': .677},
}


def evaluate_curve(predictions, samples, targets, iou_threshold=.5,
                   budgets=BUDGETS, max_detections=5):
    """Class-agnostic box detection, all images and all annotated TDs counted."""
    if not samples or not targets:
        raise ValueError('Evaluation requires images and ground-truth targets')
    ids = [s['id'] for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate sample IDs')
    allowed = set(ids)
    if set(predictions) - allowed:
        raise ValueError('Prediction from outside this evaluation split')
    by_image = defaultdict(list)
    for t in targets:
        if t['sample_id'] not in allowed:
            raise ValueError('Target from outside this evaluation split')
        by_image[t['sample_id']].append(t)
    records = []
    for sid in ids:
        candidates = predictions.get(sid, [])
        for p in candidates:
            if not math.isfinite(p['score']) or len(p['box']) != 4 or not all(map(math.isfinite, p['box'])):
                raise ValueError('Non-finite score or invalid box')
        selected = sorted(candidates, key=lambda p: p['score'], reverse=True)[:max_detections]
        matched, _ = match_predictions(selected, by_image[sid], iou_threshold)
        records.extend((p['score'], int(gt is not None)) for p, gt in matched)
    records.sort(key=lambda row: row[0], reverse=True)  # Stable, like COCO mergesort.
    n_images, n_gt = len(ids), len(targets)
    tp = fp = 0
    recalls, precisions = [], []
    curve = [dict(threshold=None, tp=0, fp=0, fpi=0., recall=0.)]
    for index, (score, is_tp) in enumerate(records):
        tp += is_tp
        fp += 1 - is_tp
        recalls.append(tp / n_gt)
        precisions.append(tp / (tp + fp))
        if index == len(records) - 1 or records[index + 1][0] != score:
            curve.append(dict(threshold=score, tp=tp, fp=fp,
                              fpi=fp / n_images, recall=tp / n_gt))
    envelope = precisions.copy()
    for i in range(len(envelope) - 2, -1, -1):
        envelope[i] = max(envelope[i], envelope[i + 1])
    # Includes the standard recall=0 point, and zero beyond maximum recall.
    ap101 = sum(next((p for r, p in zip(recalls, envelope) if r >= q / 100), 0.)
                for q in range(101)) / 101
    ap_integral = sum((r - (recalls[i - 1] if i else 0.)) * envelope[i]
                      for i, r in enumerate(recalls))
    points = []
    for budget in budgets:
        eligible = [c for c in curve if c['fpi'] <= budget + 1e-12]
        chosen = max(eligible, key=lambda c: (c['recall'], -c['fp']))
        points.append(dict(budget=budget, **chosen))
    return dict(images=n_images, targets=n_gt, predictions=len(records), max_detections=max_detections,
                iou=iou_threshold, ap101=ap101, ap_integral=ap_integral,
                operating_points=points, full_output=curve[-1], curve=curve)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = ROOT / 'runs/teacher_comparison'
    out.mkdir(parents=True, exist_ok=True)
    m = manifest()
    sources = [
        ('current_yoloe', '当前 YOLOE / Top-5', 'runs/yoloe_top5'),
        ('fusion_v1', 'DINO + 检测器融合 v1', 'runs/top5_detection'),
        ('aux_yoloe', '补标 YOLOE', 'runs/top5_detection_v2'),
        ('fusion_v3', '辅助 DINO 融合 v3', 'runs/top5_detection_v3'),
        ('yolo26n', '原始 YOLO26n / Top-5', None),
    ]
    result = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                  manifest=m['fingerprint'], max_detections=5, teacher=TEACHER,
                  teacher_split_confirmed=False, budgets=list(BUDGETS), methods={})
    for key, name, run in sources:
        method = dict(name=name, splits={})
        for split in ('val', 'test'):
            path = ROOT / run / f'{split}_evaluation.json' if run else ROOT / 'artifacts/detections.json'
            if key == 'current_yoloe' and split == 'test':
                path = out / 'current_runtime/test_evaluation.json'
            raw = read_json(path)
            if raw.get('manifest', raw.get('manifest_fingerprint')) != m['fingerprint']:
                raise ValueError(f'Manifest mismatch: {path}')
            samples = [s for s in m['samples'] if s['split'] == split]
            targets = [t for t in m['targets'] if t['split'] == split]
            ids = {s['id'] for s in samples}
            predictions = {sid: ps for sid, ps in raw['predictions'].items() if sid in ids}
            if set(predictions) != ids:
                raise ValueError(f'Missing prediction image entries: {path}')
            scores = {str(iou): evaluate_curve(predictions, samples, targets, iou) for iou in IOUS}
            method['splits'][split] = dict(source=str(path.relative_to(ROOT)), source_sha256=sha256(path), scores=scores)
        result['methods'][key] = method
    fresh = read_json(out / 'current_runtime/test_evaluation.json')
    old = read_json(ROOT / 'runs/yoloe_top5/test_evaluation.json')
    result['fresh_inference_exactly_matches_previous'] = fresh['predictions'] == old['predictions']
    result['evaluator_sha256'] = sha256(ROOT / 'baseline/teacher_comparison.py')
    save_json(out / 'comparison.json', result)
    report(result, out)
    plot(result, out)
    for key, method in result['methods'].items():
        s = method['splits']['test']['scores']['0.5']
        print(key, 'AP101=', round(s['ap101'], 6), 'FROC=', [round(p['recall'], 6) for p in s['operating_points']])


def report(result, out):
    current = result['methods']['current_yoloe']['splits']['test']['scores']
    text = '''# 与老师 DINO 基线的数值对照

本次对当前 YOLOE 的 121 张 2025 年测试图重新执行推理；其余已评估模型使用冻结预测重新计分。
全部模型每张图最多保留 5 个框。未重新训练、未修改模型、未修改标注、未改变部署阈值。
老师的测试划分和 AP 算法尚未确认，因此本报告只能比较数字，不能证明同条件下优于老师模型。

结论：部分指标超过，尚未全面超过。IoU≥0.5 时，当前 YOLOE 在 FPI=2、4 两档的召回率超过老师，AP 为 40.10%，低于老师的 49.20%。此前 DINO 融合 v1 的 AP 为 51.37%，数值高于老师 2.17 个百分点；FPI=1、2、4 三档也更高，但最低两档仍略低。

## 当前 YOLOE 的完整对照

FPI = 未匹配预测框数量 / 全部图像数量。表内 FPI 列是预算以内的目标召回率，数值越大越好。
AP 为指定单个 IoU 阈值下的检测 AP，采用 COCO 式 101 点精度包络；不是 AP50:95，也不是发展预测 AP。

| IoU | 方法 | FPI≤0.25 | FPI≤0.5 | FPI≤1 | FPI≤2 | FPI≤4 | AP |
|---|---|---:|---:|---:|---:|---:|---:|
'''
    for iou in IOUS:
        key = str(iou)
        teacher, score = TEACHER[key], current[key]
        ap = f"{teacher['ap']:.2%}" if teacher['ap'] is not None else '原表空白'
        text += f"| {iou} | 老师 DINO | " + ' | '.join(f'{v:.2%}' for v in teacher['recall']) + f' | {ap} |\n'
        text += f"| {iou} | 当前 YOLOE | " + ' | '.join(f"{p['recall']:.2%}" for p in score['operating_points']) + f" | {score['ap101']:.2%} |\n"
        delta = [(p['recall'] - r) * 100 for p, r in zip(score['operating_points'], teacher['recall'])]
        dap = f"{(score['ap101']-teacher['ap'])*100:+.2f} pp" if teacher['ap'] is not None else '—'
        text += f'| {iou} | 差值 | ' + ' | '.join(f'{v:+.2f} pp' for v in delta) + f' | {dap} |\n'
    score = current['0.5']
    full = score['full_output']
    text += f'''
IoU≥0.5 时，完整 Top-5 输出命中 {full['tp']}/{score['targets']}（{full['recall']:.2%}），
同时产生 {full['fp']} 个未匹配框（FPI={full['fpi']:.4f}）。这解释了之前的 85.48% 为什么不能直接对比老师的 FPI=4。
本次扫描分数阈值后，在 FPI≤4 的约束下仍可保留全部 106 个命中：其实际 FPI 为 {score['operating_points'][-1]['fpi']:.4f}，未匹配框为 {score['operating_points'][-1]['fp']} 个。这是曲线上的测试集工作点，不改写默认部署阈值。

![FROC 数值对照](froc_comparison.png)

## 既有模型全部结果（IoU≥0.5，测试集）

| 方法 | FPI≤0.25 | FPI≤0.5 | FPI≤1 | FPI≤2 | FPI≤4 | AP101 | AP 全点积分 |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for method in result['methods'].values():
        s = method['splits']['test']['scores']['0.5']
        text += f"| {method['name']} | " + ' | '.join(f"{p['recall']:.2%}" for p in s['operating_points'])
        text += f" | {s['ap101']:.2%} | {s['ap_integral']:.2%} |\n"
    text += '''
## DINO 融合 v1 的四档 IoU 结果（测试集）

| IoU | FPI≤0.25 | FPI≤0.5 | FPI≤1 | FPI≤2 | FPI≤4 | AP101 | 老师 AP |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for iou in IOUS:
        s = result['methods']['fusion_v1']['splits']['test']['scores'][str(iou)]
        teacher_ap = TEACHER[str(iou)]['ap']
        teacher_text = f'{teacher_ap:.2%}' if teacher_ap is not None else '原表空白'
        text += f'| {iou} | ' + ' | '.join(f"{p['recall']:.2%}" for p in s['operating_points'])
        text += f" | {s['ap101']:.2%} | {teacher_text} |\n"
    text += '''
此表用于完整呈现既有结果，没有根据测试集重新挑选或替换默认模型。融合方法使用多帧红外信息，与老师“红外单源”的时序输入条件可能不同。

## 当前 YOLOE 验证集（2024 年，98 张图 / 104 个目标）

| IoU | FPI≤0.25 | FPI≤0.5 | FPI≤1 | FPI≤2 | FPI≤4 | AP101 |
|---|---:|---:|---:|---:|---:|---:|
'''
    for iou in IOUS:
        s = result['methods']['current_yoloe']['splits']['val']['scores'][str(iou)]
        text += f'| {iou} | ' + ' | '.join(f"{p['recall']:.2%}" for p in s['operating_points']) + f" | {s['ap101']:.2%} |\n"
    text += '''
## 可复现口径和限制

- 目标：所有标注 TD 合并为一个检测类别；发展/不发展标签不参与几何匹配。
- 每图按分数降序截断 Top-5；预测框与标注框按 IoU≥阈值贪心一对一匹配。重复检测算误报。
- 在整份评估集上扫描统一分数阈值形成 FROC；相同分数必须同时保留/删除，不能为了凑预算只留下其中的真阳性。
- 主表取 FPI 不超过预算的最高可实现召回率，不进行线性插值。完整 JSON 保存实际 FPI、TP、FP、阈值和曲线。
- 这是标准评估曲线的分数扫描，不是可直接部署的测试集阈值调参；生产阈值应在独立验证集确定。
- AP101 按全局稳定分数排序计算 101 个召回点上的精度包络；另报全点积分 AP 作为算法敏感性对照。老师 AP 插值方式未知。
- 前序日志中的 Ultralytics 默认验证数值使用不同匹配及 AP 积分实现；本次统一为 COCO 口径并独立核验，不能把两种 AP 算法的数值混用。
- 当前 YOLOE 推理沿用已冻结 conf=0.001、NMS IoU=0.5；其他方法使用各自原冻结配置。没有降低候选下限或放宽 Top-5 来抬高结果。
- 现有测试集已被前序实验反复评估，本次不是新的盲测。所有场景都有目标，无法据此估计无目标场景误报表现。
- 统计分母是 124 个目标，不是 121 张图；跨帧目标相关，不将小幅数字差异宣称为统计显著优势。
- 教师原表经项目 PPT 第 16 页 XML 核对：IoU=0.4、FPI=0.5 的值确为 0.5503；IoU=0.3 的 AP 单元格为空。
- PPT 表格标注 DINO (2023)，但参考文献 [8] 是 Caron 等 2021 年自监督 DINO 论文，年份/模型名称存在不一致；未据此擅自认定具体检测器版本。

指标参考：[COCO 官方 AP 实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)、[MONAI FROC 实现及定义](https://monai.readthedocs.io/en/0.8.1/_modules/monai/metrics/froc.html)。MONAI 示例的插值取点不等同于本报告的预算内阶梯取点，老师具体实现仍未知。

复算命令：

```powershell
.venv/Scripts/python.exe -m baseline.teacher_comparison
.venv/Scripts/python.exe -m unittest discover -s tests -p test_teacher_comparison.py
.venv/Scripts/python.exe scripts/verify_teacher_coco.py
```

`current_runtime/test_evaluation.json` 保存本次重新推理的逐图结果；
`comparison.json` 保存全部方法、两个数据划分、四个 IoU 的完整曲线及文件 SHA256。
`coco_verification.json` 保存 pycocotools 2.0.11 对 40 组 AP 及每个 FROC 阈值 TP/FP 的独立核验结果。
'''
    (out / 'README.md').write_text(text, encoding='utf-8')


def plot(result, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for iou, ax in zip(IOUS, axes.flat):
        s = result['methods']['current_yoloe']['splits']['test']['scores'][str(iou)]
        ax.step([p['fpi'] for p in s['curve']], [p['recall'] for p in s['curve']], where='post', label='Current YOLOE (Top-5)', color='#2467b2')
        ax.plot(BUDGETS, TEACHER[str(iou)]['recall'], 'o--', color='#cf6224', label='Teacher table (split unknown)')
        ax.scatter(BUDGETS, [p['recall'] for p in s['operating_points']], color='#2467b2', s=22)
        fusion = result['methods']['fusion_v1']['splits']['test']['scores'][str(iou)]
        ax.step([p['fpi'] for p in fusion['curve']], [p['recall'] for p in fusion['curve']], where='post', label='DINO + detector fusion v1', color='#26855c', alpha=.85)
        ax.set(title=f'IoU >= {iou}', xlim=(0, 4.15), ylim=(0, 1))
        ax.set_xticks([0, .5, 1, 2, 3, 4])
        ax.grid(alpha=.2)
        ax.set_xlabel('False positives per image')
        ax.set_ylabel('Target recall')
    axes[0, 0].legend(loc='lower right', fontsize=8)
    fig.suptitle('Existing 2025 test set: 121 images / 124 targets\nNumerical comparison only; teacher split and AP convention unconfirmed', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out / 'froc_comparison.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()

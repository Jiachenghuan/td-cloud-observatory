"""Document proposal experiments, including unsuccessful test evaluations."""
import argparse
from PIL import Image,ImageDraw,ImageFont
from .common import ROOT,ART,manifest,read_json,save_json
from .proposals import evaluate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',default='runs/top5_detection');args=ap.parse_args()
    out=ROOT/args.run;m=manifest();samples={s['id']:s for s in m['samples']};targets={t['id']:t for t in m['targets']}
    rows=[]
    for split in ['val','test']:
        ss=[s for s in m['samples'] if s['split']==split];tt=[t for t in m['targets'] if t['split']==split]
        for name,path in [('YOLO26n original','artifacts/detections.json'),('YOLOE26s original','artifacts/yoloe/detections.json')]:
            metric=evaluate(read_json(ROOT/path)['predictions'],ss,tt)
            rows.append(dict(split=split,name=name,metrics={k:v for k,v in metric.items() if k!='details'}))
        if (out/f'{split}_evaluation.json').exists():
            r=read_json(out/f'{split}_evaluation.json')
            rows.append(dict(split=split,name='Top5 fusion',metrics={k:v for k,v in r['metrics']['top5'].items() if k!='details'}))
    save_json(out/'comparison.json',rows)
    table='| Dataset | Method | Recall@5, IoU 0.5 | All targets covered/image | Mean boxes |\n|---|---|---:|---:|---:|\n'
    for row in rows:
        x=row['metrics'];table+=f"| {row['split']} | {row['name']} | {x['hits']}/{x['targets']} ({x['recall']:.2%}) | {x['image_all_targets_covered']:.2%} | {x['mean_proposals']:.2f} |\n"
    result=read_json(out/'test_evaluation.json');test=result['metrics']['top5']
    text=f'''# Top-5 检测实验记录

本轮实际测试集 Recall@5 = **{test['recall']:.2%} ({test['hits']}/{test['targets']})**。{'达到' if test['recall']>=.85 else '尚未达到'} 85% 目标。保留失败结果，不删除困难样本，不把验证集结果作为测试表现。

## 固定口径

每张图最终最多 5 个候选框；按融合分数排序、与真值框做 IoU≥0.5 的一对一匹配。主要指标是目标召回率，另外报告一张图所有目标都命中的比例。内部模型可以产生更多候选，但这些候选不作为额外的对外输出，也不计入 Top-5 命中。该指标不是 COCO 跨 IoU 阈值平均的 AR。

{table}

原始两条基线使用原来保存的 conf≥0.001 预测；融合使用低阈值候选，因此上表比较的是完整配置改进，不是纯粹的网络结构消融。

## 方案和复现

`locked_recipe.json` 记录选定配置、权重 SHA256、代码 SHA256、锁定时间和验证分数。DINOv3 的中心热图头使用当前帧及两个过去帧的空间特征；YOLO26n 使用当前帧，YOLOE 使用历史帧。按候选排名加权融合，做空间去重后只返回 5 个框。融合分数不是概率，也不是发展预测概率。

```powershell
.venv/Scripts/python.exe -X utf8 -m baseline.proposal_detector --sequence '实际输入.npy' --recipe '{args.run}/locked_recipe.json' --output '{args.run}/example.json'
```

独立推理只读取像素数组、模型和固定配置，不读取目标经纬度、文件名信息、真值位置或发展标签。输入为 [T,T−1,…,T−6]、(7,640,640)、[0,1] 范围的红外数据。

测试集共 {result['events']} 个事件、{test['images']} 张图；模型进程 PyTorch 峰值保留显存 {result['peak_reserved_gib']:.2f} GiB，单图推理中位数 {result['seconds_per_image_median']*1000:.1f} ms（不含模型加载和磁盘读取）。显存数据不含桌面和其他进程。

## 数据复查

- 1139 个目标均能与最佳路径资料匹配，文件名经纬度未发现不一致；仅用于标签审计。
- 跨年份划分没有相同历史时间窗口，没有精确重复的历史帧；这不等于证明没有所有形式的视觉近重复。
- 5 处训练集左边界框存在约 0.9–3.7 像素中心偏移；记录但不擅自改标签。
- 全部标注框原始大小均约 45.714 像素，代表固定地理邻域，适合增加中心定位分支；并非云团外轮廓。
- 原始文件未修改，没有移除困难样本。详见 `artifacts/detection_research/data_reaudit.json`。

## 实验边界

先在验证集做 320 组检测器候选融合比较，再训练三组中心定位头（原始、平移增强、另一随机种子），各比较 84 组融合配置。存在验证集选择偏差，不能把小验证集上的最优分数解释为稳健的总体性能。

原始首轮融合在锁定配置后评估了 2025 测试集，结果为 82.26%。后续训练依然只能用训练集、以验证集选模型；任何再次评估该测试集的结果都应明确说明它已被用过，不能称为全新的盲测。首次锁定代码保存在 `runs/top5_detection/source`。

最多 5 个框的高召回不代表高精度。测试集每图平均 5 个框，候选精度 {test['proposal_precision']:.2%}，即不少候选未匹配到标注目标。所有场景都包含目标，没有独立无目标场景数据，因此未验证空场景误报率。检测候选数量改变后的发展预测端到端表现需另行评估，不能沿用旧流程分数。

## 方法依据

- [COCO 官方评估实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)：区分目标召回与不同检测预算、IoU 阈值下的标准 AR。
- [CenterNet 原论文](https://arxiv.org/abs/1904.07850)：中心关键点检测的思路，本实现不是完整复现。
- [DINOv3 官方代码](https://github.com/facebookresearch/dinov3)：利用稠密空间特征；实际气象数据效果由本项目验证。
- [TCLNet](https://arxiv.org/abs/2010.01282)：热带气旋中心定位路线。
- [SAHI](https://arxiv.org/abs/2202.06934)：切片检测候选路线，尚未作为本轮最终配置。
- 资料库中 OFMAD-TC、SIMMKD、physics-enhanced low-intensity TC center 定位论文用于理解中心标注、运动和多帧信息；没有引入推理时不可获得的历史真值中心或风速资料。
'''
    (out/'README.md').write_text(text,encoding='utf-8')
    val=read_json(out/'val_evaluation.json');miss=[d for d in val['metrics']['top5']['details'] if d['missed']][:9]
    canvas=Image.new('RGB',(900,960),'white');draw=ImageDraw.Draw(canvas)
    for j,d in enumerate(miss):
        s=samples[d['sample_id']];g=targets[d['missed'][0]];b=g['box'];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
        left=max(0,min(640-280,int(cx-140)));top=max(0,min(640-280,int(cy-140)))
        crop=Image.open(ROOT/s['image']).convert('RGB').crop((left,top,left+280,top+280));cd=ImageDraw.Draw(crop)
        for p in val['predictions'][s['id']]:cd.rectangle([p['box'][0]-left,p['box'][1]-top,p['box'][2]-left,p['box'][3]-top],outline='orange',width=2)
        cd.rectangle([b[0]-left,b[1]-top,b[2]-left,b[3]-top],outline='lime',width=2)
        x=(j%3)*300+10;y=(j//3)*320+30;canvas.paste(crop,(x,y));draw.text((x,y-20),s['id'].split('/')[1][:30],fill='black')
    canvas.save(out/'validation_misses.png')
    print(out/'README.md')


if __name__=='__main__':main()

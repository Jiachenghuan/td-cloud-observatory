"""Detection and fixed-forecaster comparison for the YOLOE experiment."""
import csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .common import ROOT, ART, read_json, save_json, manifest


def main():
    out=ROOT/'runs/yoloe_report';out.mkdir(parents=True,exist_ok=True)
    configs={'YOLO26n':(ART,ROOT/'runs/detection/yolo26n_baseline'),
             'YOLOE-26s':(ART/'yoloe',ROOT/'runs/detection/yoloe26s_baseline')}
    reports={}
    for name,(art,run) in configs.items():
        with (run/'results.csv').open(encoding='utf-8') as f:history=list(csv.DictReader(f))
        best=max(history,key=lambda x:float(x['metrics/mAP50-95(B)']))
        reports[name]=dict(detections=read_json(art/'detections.json'),
            val=read_json(art/'detector_val_ultralytics.json'),test=read_json(art/'detector_test_ultralytics.json'),
            resources=read_json(run/'resource_usage.json'),epochs=len(history),best_epoch=int(best['epoch']),history=history)
    audit=read_json(ROOT/'runs/detection/yoloe26s_baseline/model_audit.json')
    pipelines={};verifications={}
    for name,old_dir in [('frozen_dinov3','runs/forecast_dinov3/transformer_seed42'),
                          ('finetuned_dinov3','runs/finetune_dinov3/transformer_seed42')]:
        pipelines[name]={'YOLO26n':read_json(ROOT/old_dir/'pipeline_results.json'),
                         'YOLOE-26s':read_json(ROOT/f'runs/yoloe_pipeline/{name}/pipeline_results.json')}
        verifications[name]=read_json(ROOT/f'runs/inference_yoloe/{name}/verification.json')
        assert verifications[name]['passed']
    save_json(out/'summary.json',dict(detectors=reports,pipelines=pipelines,model_audit=audit,inference_verifications=verifications))
    r=reports['YOLOE-26s'];old=reports['YOLO26n']
    lines=['# YOLOE 检测对照结果','',
        '已使用官方 YOLOE-26s 预训练权重构建纯检测模型，按项目框标注监督微调，并接入现有两套 DINOv3 预测模型。原 YOLO26n 结果保留。','',
        '## 如何使用 YOLOE','',
        '- 从 `yoloe-26s.yaml` 构建检测网络，加载 `yoloe-26s-seg.pt` 的匹配参数；移除分割分支，不制造矩形伪掩码。',
        '- 使用官方 `YOLOEPETrainer`，以类别文本 `tropical depression` 生成并融合文本嵌入，然后监督训练固定单类别检测器。',
        '- 文本编码器只用于初始化；保存后的微调模型推理不需要再加载文本编码器，也不属于动态改词的零样本检测实验。',
        f"- 初始化融合后可训练参数：{audit['trainable_parameters']:,}；全部检测网络参与训练。",
        '- 原始图像、框标注及 train/val/test 划分保持一致；类别 ID 仍为 0，仅在派生配置中将 TD 展开成英文名称。',
        '- 640 输入、batch=8、AdamW、lr=0.0003、nbs=16，最大 30 轮、patience=10；增强及 seed42 与原检测实验一致。',
        f"- 实际训练 {r['epochs']} 轮；按训练内验证 mAP50–95 保留第 {r['best_epoch']} 轮。独立评价对两模型统一使用 conf=0.001、IoU 参数 0.5、max_det=20。",
        '- YOLOE 使用 s 规模、原模型是 n 规模，预训练任务也不同，因此不是同参数量的单因素消融。','',
        '## 检测结果','',
        '固定阈值分别根据验证集 F1 选择；一对一几何匹配 IoU≥0.5。AP 为独立 Ultralytics 检测验证器计算值。','',
        '| 模型 | 划分 | AP50 | AP50–95 | Precision | Recall | F1 | 阈值 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name,x in reports.items():
        for split in ('val','test'):
            m=x['detections']['metrics'][split];a=x[split]
            lines.append(f"| {name} | {split} | {a['metrics/mAP50(B)']:.4f} | {a['metrics/mAP50-95(B)']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {x['detections']['threshold']} |")
    lines += ['', '## 固定下游模型的完整流程','',
        '仅更换检测器及其验证集阈值。DINOv3 骨干、时序头和分类阈值保持各自原有设置，重新从 YOLOE 检测框裁剪 7 帧。类别判错计一个 FP 和一个 FN，漏检与多余检测计入。','',
        '| 下游模型 | 检测器 | 测试类别感知 Precision | Recall | F1 | 条件预测 AP |',
        '|---|---|---:|---:|---:|---:|']
    for mode,ps in pipelines.items():
        for name,p in ps.items():
            t=p['metrics']['test'];ap=t['conditional_forecast_metrics'].get('average_precision')
            aps=f'{ap:.4f}' if ap is not None else 'NA'
            lines.append(f"| {mode} | {name} | {t['class_aware_precision']:.4f} | {t['class_aware_recall']:.4f} | {t['class_aware_f1']:.4f} | {aps} |")
    a=r['test'];b=old['test'];new_m=r['detections']['metrics']['test'];old_m=old['detections']['metrics']['test']
    lines += ['', '## 观察','',
        f"测试 AP50 差值 {a['metrics/mAP50(B)']-b['metrics/mAP50(B)']:+.4f}，召回率差值 {new_m['recall']-old_m['recall']:+.4f}，检测 F1 差值 {new_m['f1']-old_m['f1']:+.4f}。",
        f"YOLOE 测试匹配正确 {new_m['tp']} 个，误报 {new_m['fp']} 个，漏检 {new_m['fn']} 个。",
        '本轮召回提高伴随误报增加，AP50 下降；与微调 DINOv3 串联略升，与冻结 DINOv3 串联下降。因此保留为对照模型，不将其自动替换成默认检测器。',
        '这里只是 seed42 的一次对照；不能把 s/n 模型规模差异或预训练差异全部归因于开放词汇机制。条件预测 AP 的匹配样本集合随检测器变化，不能视为完全相同样本上的分类比较。','',
        '## 资源与验收','', '| 模型 | 训练及训练内验证分钟 | PyTorch 峰值预留显存 GiB |', '|---|---:|---:|']
    for name,x in reports.items():
        z=x['resources'];lines.append(f"| {name} | {z['seconds']/60:.1f} | {z['peak_reserved_gib']:.3f} |")
    lines += ['', '所有阶段在 RTX 5070 12GB 上顺序完成。显存为 PyTorch 分配器统计，不包含桌面、CUDA 上下文及其他进程。','',
        '- 先完成小样本训练检查，再从同一预训练源重新启动完整训练；小样本结果未用于挑选超参数。',
        '- 官方 YOLOE 权重及 MobileCLIP2 文本权重均校验了 release SHA256；新增 CLIP 依赖固定到提交。',
        '- 两套下游模型均通过保存后仅输入 7 帧 NPY 的独立推理验收，未向推理入口提供真实中心或类别。',
        '- 新检测结果、裁剪缓存和流水线结果使用独立目录；原基线未覆盖。','',
        '## 限制','',
        '- 现有原图都含目标，尚不能评价完全无目标场景的误报能力。',
        '- 历史窗口跨划分近重复、独立发展标签重算及 OOF 检测裁剪仍未完成。',
        '- 本轮是固定类别框检测微调，没有分割监督，也没有检验开放词汇的零样本或视觉提示能力。',
        '- 没有依据测试分数重新调检测阈值或下游分类阈值。','',
        '## 文件','',
        '- `runs/detection/yoloe26s_baseline/weights/best.pt`：正式检测权重。',
        '- `artifacts/yoloe/detections.json`：验证集阈值、检测结果及数据指纹。',
        '- `runs/yoloe_pipeline/`：两套下游串联评价；`runs/inference_yoloe/`：独立推理验证。',
        '- `runs/logs_yoloe/`：训练和评价日志；`weights/yoloe/provenance.json`：权重来源。',
        '- 本目录 `summary.json`、`detection_comparison.png`、`test_examples.png`。',
        '- 官方方法：[YOLOE 检测微调说明](https://docs.ultralytics.com/models/yoloe/#train-usage)。','']
    (out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4))
    labels=['AP50','AP50-95','Precision','Recall','F1'];x=np.arange(5)
    for i,(name,v) in enumerate(reports.items()):
        m=v['detections']['metrics']['test'];a=v['test']
        vals=[a['metrics/mAP50(B)'],a['metrics/mAP50-95(B)'],m['precision'],m['recall'],m['f1']]
        ax.bar(x+(i-.5)*.35,vals,.35,label=name)
    ax.set_xticks(x,labels);ax.set_ylim(0,1);ax.set_title('Test detection comparison');ax.legend()
    fig.tight_layout();fig.savefig(out/'detection_comparison.png',dpi=160);plt.close(fig)
    # Predetermined first six test images; do not select favorable examples.
    m=manifest();samples=[s for s in m['samples'] if s['split']=='test'][:6]
    fig,axes=plt.subplots(2,3,figsize=(12,8));examples=[]
    for ax,s in zip(axes.flat,samples):
        ax.imshow(Image.open(ROOT/s['image']),cmap='gray');ax.set_axis_off()
        gt=[t for t in m['targets'] if t['sample_id']==s['id']]
        preds=[p for p in r['detections']['predictions'][s['id']] if p['score']>=r['detections']['threshold']]
        for items,color in [(gt,'lime'),(preds,'orange')]:
            for p in items:
                x0,y0,x1,y1=p['box'];ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=color,lw=1.3))
        ax.set_title(f"Test #{len(examples)+1}: GT={len(gt)}, predicted={len(preds)}",fontsize=9)
        examples.append(dict(sample=s['id'],ground_truth=gt,predictions=preds))
    fig.suptitle('First six test images: green = ground truth; orange = YOLOE',fontsize=12)
    fig.tight_layout();fig.savefig(out/'test_examples.png',dpi=150);plt.close(fig)
    save_json(out/'test_examples.json',examples)
    print(dict(test=r['test'],metrics=new_m),flush=True)


if __name__=='__main__':main()

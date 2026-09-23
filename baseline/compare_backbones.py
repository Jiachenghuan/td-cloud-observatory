"""Compare frozen backbones; select heads on validation AP only."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT, ART, read_json, save_json


def main():
    out=ROOT/'runs/dinov3_report';out.mkdir(parents=True,exist_ok=True)
    modes=('current','mean','transformer')
    runs={'DINOv2-S':'runs/forecast','DINOv3-B':'runs/forecast_dinov3'}
    results={};pipelines={};selected={};perturb={}
    for name,path in runs.items():
        results[name]={m:read_json(ROOT/path/f'{m}_seed42/results.json') for m in modes}
        pipelines[name]={m:read_json(ROOT/path/f'{m}_seed42/pipeline_results.json') for m in modes}
        perturb[name]={m:read_json(ROOT/path/f'{m}_seed42/perturbation_results.json') for m in modes}
        selected[name]=max(modes,key=lambda m:results[name][m]['metrics']['val']['average_precision'])
    old_meta=read_json(ART/'features_oracle_metadata.json')
    new_meta=read_json(ART/'dinov3/features_oracle_metadata.json')
    for key in ('manifest','crop_size','size','train_views','seed','normalization','representation','history'):
        assert old_meta['signature'][key]==new_meta['signature'][key],key
    det=read_json(ART/'detections.json')
    smoke=read_json(ART/'dinov3/smoke_test.json')
    resources={k:read_json(ART/f'dinov3/features_{k}_metadata.json') for k in ('oracle','detections','perturb')}
    verification_path=ROOT/'runs/inference_dinov3/verification.json'
    verification=read_json(verification_path) if verification_path.exists() else None
    save_json(out/'summary.json',dict(results=results,pipelines=pipelines,perturbations=perturb,
        selected_by_validation_AP=selected,features=resources,model=smoke,detector_metrics=det['metrics'],
        standalone_inference_verification=verification))
    lines=['# DINOv3 初期 baseline 对照','',
        '在同一数据划分、检测器、裁剪窗口、训练扰动、随机种子及预测头训练设置下，将冻结 DINOv2-S 换为用户提供的 DINOv3 ViT-B/16。全部预测头重新训练；DINOv2 文件保留。','',
        '## 实验设置','',
        f"- 权重目录：`{new_meta['signature']['model']}`。",
        f"- 本地权重 SHA256：`{smoke['hashes']['model.safetensors']}`。",
        '- DINOv3：85,660,416 参数，隐藏维度 768；CLS 与图像 patch 均值拼接成每帧 1536 维特征；均值不含 4 个 register tokens。',
        '- 输入：7 帧固定地理窗口，原图 128×128 放大至 224×224，灰度重复三通道，ImageNet 归一化。保持前轮的双线性裁剪预处理，以便对照。',
        '- 视觉骨干冻结，BF16 前向，特征以 FP16 缓存。三个头：当前帧、时间平均、两层时序 Transformer；宽度均为 128。',
        '- AdamW，学习率 0.0003，batch=64，seed=42；最多 100 轮，验证 AP 早停 patience=15；分类阈值仅依据验证 F1。',
        '- 使用已有 YOLO26n 权重及验证集选择的 0.15 检测阈值。检测测试 AP50=0.4060，召回率=0.4677。',
        '- 本轮同时改变了模型代际、规模和 patch 大小，不能把差异全部归因于 DINOv3 算法。','',
        '## 真实位置裁剪的预测结果','',
        'AP 为 average precision；这部分排除了定位误差，不是完整流程成绩。','',
        '| 骨干 | 预测头 | 验证 AP | 测试 AP | 测试 F1 | 测试 AUROC | 测试 Brier | 最佳轮次 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for name in runs:
        for mode,r in results[name].items():
            v=r['metrics']['val'];t=r['metrics']['test']
            lines.append(f"| {name} | {mode} | {v['average_precision']:.4f} | {t['average_precision']:.4f} | {t['f1']:.4f} | {t['roc_auc']:.4f} | {t['brier']:.4f} | {r['best_epoch']} |")
    base=results['DINOv3-B']['current']['constant_prevalence_baseline']['test']
    lines += ['',f"常数先验：测试 AP={base['average_precision']:.4f}，F1={base['f1']:.4f}，Brier={base['brier']:.4f}。F1 对应全部判为发展。",'',
        '## 实际检测框串联结果','',
        '一对一 IoU≥0.5；类别判错计一个 FP 和一个 FN，漏检和多余检测均计入。条件 AP 只评价成功匹配的目标。','',
        '| 骨干 | 预测头 | 类别感知 Precision | Recall | F1 | 条件 AP |',
        '|---|---|---:|---:|---:|---:|']
    for name in runs:
        for mode,p in pipelines[name].items():
            t=p['metrics']['test']
            lines.append(f"| {name} | {mode} | {t['class_aware_precision']:.4f} | {t['class_aware_recall']:.4f} | {t['class_aware_f1']:.4f} | {t['conditional_forecast_metrics']['average_precision']:.4f} |")
    old=results['DINOv2-S'][selected['DINOv2-S']]['metrics']['test']
    new=results['DINOv3-B'][selected['DINOv3-B']]['metrics']['test']
    lines += ['', '## 结果解释','',
        f"各骨干分别按验证 AP 选择：DINOv2-S 为 {selected['DINOv2-S']}，DINOv3-B 为 **{selected['DINOv3-B']}**。未依据测试集换头或调参。",
        f"所选模型的测试 AP 从 {old['average_precision']:.4f} 变为 {new['average_precision']:.4f}（差值 {new['average_precision']-old['average_precision']:+.4f}），F1 从 {old['f1']:.4f} 变为 {new['f1']:.4f}。",
        f"DINOv3 所选模型的测试 F1 {'高于' if new['f1']>base['f1'] else '未超过'}全部判为发展的简单基线。单种子、少量相关事件的结果不能用于声称显著提升。",'',
        f"DINOv3 所选模型使用验证集阈值 {new['threshold']:.8f}；测试 Brier={new['brier']:.4f}（越低越好），DINOv2 对应值为 {old['brier']:.4f}。极低阈值与较差 Brier 提示概率过度自信或分布差异，需要进一步诊断；当前概率不应当作已校准置信度。",'',
        '## 资源','', '| 阶段 | 秒 | PyTorch 峰值预留显存 GiB |','|---|---:|---:|']
    for kind,r in resources.items():lines.append(f"| DINOv3 {kind} 特征 | {r['seconds']:.1f} | {r['peak_reserved_gib']:.3f} |")
    for mode,r in results['DINOv3-B'].items():lines.append(f"| DINOv3 {mode} 头训练及验证 | {r['seconds']:.1f} | {r['peak_reserved_gib']:.3f} |")
    lines += ['', '各阶段在 RTX 5070 12GB 上顺序完成。统计不含桌面、CUDA 上下文和其他进程；冻结提特征的显存不代表全量微调所需显存。', '',
        '## 限制与后续','',
        '- 检测召回率仍限制串联结果；本轮只比较视觉骨干，未重新调检测器。',
        '- 训练使用真实中心和固定随机扰动，尚未使用事件分组 OOF 检测裁剪。',
        '- 尚未完成历史窗口跨划分近重复审计和独立发展标签重算；全图均有目标，缺少空场景评价。',
        '- 本轮完成裁剪位置扰动测试，未训练区域分割、SAM 或标签重构。',
        '- 后续优先检查标签/阈值泛化与检测漏检，再开展适配训练和多种子实验。','',
        '## 输出','',
        '- 特征及 SHA256：`artifacts/dinov3/`。',
        '- 权重、逐样本预测、扰动及串联评价：`runs/forecast_dinov3/{current,mean,transformer}_seed42/`。',
        '- 训练日志：`runs/logs_dinov3/`。',
        '- 完整汇总：`summary.json`；对比图：`backbone_comparison.png`。',
        '- 模型输出处理参考：[Transformers DINOv3 文档](https://huggingface.co/docs/transformers/model_doc/dinov3)。','']
    if verification:
        lines += ['## 独立推理验收','',
            f"通过：保存权重后，仅输入 7 帧 NPY，输出 {verification['detections']} 个检测及预测。与缓存串联评价的最大概率差为 {verification['max_probability_difference']:.8f}。",
            '记录：`runs/inference_dinov3/verification.json`；预测：`runs/inference_dinov3/prediction.json`。','']
    (out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    x=np.arange(len(modes))
    for j,metric in enumerate(('average_precision','f1')):
        for i,name in enumerate(runs):
            axes[j].bar(x+(i-.5)*.34,[results[name][m]['metrics']['test'][metric] for m in modes],.34,label=name)
        axes[j].axhline(base[metric],color='gray',ls='--',label='Constant prior')
        axes[j].set_xticks(x,modes);axes[j].set_ylim(0,1)
        axes[j].set_title('Test, ground-truth crops: '+('AP' if j==0 else 'F1'))
        axes[j].legend(loc='upper center',ncol=3,fontsize=8)
    fig.tight_layout();fig.savefig(out/'backbone_comparison.png',dpi=160);plt.close(fig)
    print(dict(selected=selected,test=new),flush=True)


if __name__=='__main__':main()

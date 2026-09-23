"""Report fine-tuning, generalization curves, deployment parity, and real pipeline metrics."""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .common import ROOT, ART, read_json, save_json
from .forecast import load_head, probabilities, metrics


def main():
    model_dir=ROOT/'runs/finetune_dinov3/transformer_seed42'
    out=ROOT/'runs/finetune_report';out.mkdir(parents=True,exist_ok=True)
    r=read_json(model_dir/'results.json');cfg=r['config']
    frozen=read_json(ROOT/'runs/forecast_dinov3/transformer_seed42/results.json')
    old=read_json(ROOT/'runs/forecast/transformer_seed42/results.json')
    pipe=read_json(model_dir/'pipeline_results.json')
    frozen_pipe=read_json(ROOT/'runs/forecast_dinov3/transformer_seed42/pipeline_results.json')
    audit=read_json(model_dir/'parameter_audit.json');verify=read_json(ROOT/'runs/inference_finetune/verification.json')
    head,c=load_head(model_dir/'best.pt')
    cache=torch.load(ART/'dinov3_finetune/features_oracle.pt',map_location='cpu',weights_only=False)
    assert cache['signature']==c['feature_signature'] and cache['model_commit']==c['feature_model_commit']
    deployment={};parity={}
    for split in ('train','val','test'):
        ids=[i for i,x in enumerate(cache['records']) if x['split']==split and x['variant']=='clean']
        ps=probabilities(head,cache['features'][ids],c['mean'],c['std'])
        ys=[cache['records'][i]['label'] for i in ids]
        deployment[split]=metrics(ys,ps,c['threshold'])
        if split!='train':
            direct=read_json(model_dir/f'{split}_predictions.json')
            assert [x['target_id'] for x in direct]==[cache['records'][i]['target_id'] for i in ids]
            parity[split]=float(np.max(np.abs(ps-np.array([x['probability'] for x in direct]))))
    assert verify['passed'] and audit['passed']
    summary=dict(finetune=r,frozen=frozen,original_dinov2=old,pipeline=pipe,frozen_pipeline=frozen_pipe,
        exported_model_metrics=deployment,direct_vs_exported_max_probability_difference=parity,
        parameter_audit=audit,standalone_verification=verify)
    save_json(out/'summary.json',summary)
    h=r['history'];epochs=[x['epoch'] for x in h]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(epochs,[x['train_loss'] for x in h],label='Train (augmented, during updates)')
    axes[0].plot(epochs,[x['val_loss'] for x in h],label='Validation')
    axes[0].set_ylabel('Binary cross-entropy');axes[0].legend(fontsize=8)
    axes[1].plot(epochs,[x['val_AP'] for x in h],label='Fine-tuned validation AP')
    axes[1].axhline(frozen['metrics']['val']['average_precision'],ls='--',color='gray',label='Frozen DINOv3 validation AP')
    axes[1].set_ylabel('Average precision');axes[1].set_ylim(0,1);axes[1].legend(fontsize=8)
    for ax in axes:ax.axvline(r['best_epoch'],ls=':',color='red',alpha=.6);ax.set_xlabel('Epoch')
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=160);plt.close(fig)
    lines=['# DINOv3 最后两层微调结果','',
        '本轮从本地 DINOv3 ViT-B/16 预训练权重开始，解冻最后两个 Transformer block 及最终 LayerNorm，并联合训练时序预测头。骨干实际参与反向传播；前十层与输入嵌入保持冻结。','',
        '## 训练配置','',
        f"- 可训练骨干参数：{cfg['trainable_backbone_parameters']:,}；预测头：{cfg['trainable_head_parameters']:,}。",
        '- 7 帧输入、128 原图窗口→224、CLS+patch 均值；沿用前轮的训练目标、两份固定框扰动和数据划分。',
        '- 预测头重新初始化，结构与前轮 Transformer 相同；归一化统计沿用仅由训练集计算的值。',
        f"- AdamW，骨干学习率 {cfg['backbone_lr']}，预测头 {cfg['head_lr']}；权重衰减 0.01；2 轮 warmup 后 cosine 衰减。",
        f"- microbatch={cfg['batch']}，梯度累积 {cfg['accumulation']} 次，有效 batch={cfg['effective_batch']}；BF16 骨干、FP32 头，梯度检查点。",
        f"- 最多 {cfg['epochs']} 轮，至少 {cfg['min_epochs']} 轮后允许 patience={cfg['patience']} 早停；实际 {len(h)} 轮，最佳第 **{r['best_epoch']}** 轮。",
        '- 权重按验证 AP 选取；分类阈值按选定权重的验证 F1 选择。测试集不参与训练、选轮次和调阈值。',
        '- 本轮同时改变学习率、有效 batch 和头初始化策略，因此是完整微调方案对照，不是只改变一个变量的消融。','',
        '## 真实位置裁剪下的对比','',
        '| 方案 | 验证 AP | 测试 AP | 测试 F1 | 测试 AUROC | 测试 Brier | 阈值 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,x in [('冻结 DINOv2-S + Transformer',old),('冻结 DINOv3-B + Transformer',frozen),('微调 DINOv3-B 最后两层',r)]:
        v=x['metrics']['val'];t=x['metrics']['test']
        lines.append(f"| {name} | {v['average_precision']:.4f} | {t['average_precision']:.4f} | {t['f1']:.4f} | {t['roc_auc']:.4f} | {t['brier']:.4f} | {t['threshold']:.6f} |")
    const=frozen['constant_prevalence_baseline']['test']
    lines += ['',f"常数先验：测试 AP={const['average_precision']:.4f}，F1={const['f1']:.4f}，Brier={const['brier']:.4f}。AP 越高越好；Brier 越低越好。",'',
        '## 实际检测框的完整流程','',
        '复用原 YOLO26n 和检测阈值 0.15，一对一 IoU≥0.5，统计漏检、多余检测和类别错误。','',
        '| 方案 | 测试 Precision | Recall | 类别感知 F1 | 条件预测 AP |',
        '|---|---:|---:|---:|---:|']
    for name,p in [('冻结 DINOv3',frozen_pipe),('微调 DINOv3',pipe)]:
        t=p['metrics']['test']
        lines.append(f"| {name} | {t['class_aware_precision']:.4f} | {t['class_aware_recall']:.4f} | {t['class_aware_f1']:.4f} | {t['conditional_forecast_metrics']['average_precision']:.4f} |")
    t=r['metrics']['test'];f=frozen['metrics']['test']
    lines += ['', '## 训练与泛化','',
        f"相对冻结 DINOv3，微调测试 AP 差值 {t['average_precision']-f['average_precision']:+.4f}，F1 差值 {t['f1']-f['f1']:+.4f}，Brier 差值 {t['brier']-f['brier']:+.4f}。",'',
        '| 导出权重后的真实位置裁剪 | 样本数 | AP | F1 | Brier |','|---|---:|---:|---:|---:|']
    for split,x in deployment.items():lines.append(f"| {split} | {x['n']} | {x['average_precision']:.4f} | {x['f1']:.4f} | {x['brier']:.4f} |")
    lines += ['', '训练曲线见 `learning_curves.png`。训练损失是在有扰动输入及参数更新过程中统计的，验证损失是在每轮结束后统计的。导出表使用同一固定最佳模型和无扰动裁剪，便于判断训练与验证的差距。',
        f"第 {h[-1]['epoch']} 轮训练损失降到 {h[-1]['train_loss']:.4f}，验证损失却升至 {h[-1]['val_loss']:.4f}，而最佳验证 AP 出现在第 {r['best_epoch']} 轮。这轮实验呈现明显过拟合，不支持仅靠增加训练轮数解决问题。",
        '真实位置裁剪的小幅改善未转化为完整流程改善。优先检查事件泛化、标签和检测裁剪分布，再比较更强正则化、LoRA 或逐步解冻；不能将本轮结果解释为所有微调方式都无效。',
        '', '## 验收和资源','',
        f"- 梯度检查通过，导出权重审计发现 {audit['changed_tensor_count']} 个骨干张量变化；所有冻结张量逐元素保持不变，用户原始权重文件 SHA256 保持不变。",
        f"- 保存权重后完成独立 7 帧 NPY 推理，最大概率差 {verify['max_probability_difference']:.8f}（相对缓存串联评估）。",
        f"- 直接微调评估与导出后 FP16 特征缓存评估最大概率差：val={parity['val']:.6f}，test={parity['test']:.6f}；由批大小/低精度路径差异产生，两种结果均保留。",
        f"- 训练及逐轮验证耗时 {r['seconds']/60:.1f} 分钟；PyTorch 峰值预留显存 {r['peak_reserved_gib']:.3f} GiB，分配显存 {r['peak_allocated_gib']:.3f} GiB；不含桌面、CUDA 上下文和其他进程。",'',
        '## 范围和限制','',
        '- 已做的是最后两层微调，尚未全量解冻 12 层；不能据此排除其他微调策略。',
        '- 本轮只有 seed42，测试仅 21 个事件；不能将小幅差异视为显著提升。',
        '- 沿用原数据标签；历史窗口跨划分近重复、独立发展标签重算和 OOF 检测裁剪尚待完成。',
        '- SAM、区域勾画与标签重构尚未纳入；检测召回率仍限制完整流程。', '',
        '## 文件','',
        '- `runs/finetune_dinov3/transformer_seed42/backbone/`：微调后的完整骨干，可离线加载。',
        '- 同目录 `best.pt`：配套时序预测头及归一化、阈值；`training_best.pt`：选定可训练参数；`last.pt`：最后一轮参数、优化器和调度器快照。',
        '- 同目录 `config.json`、`history.json`、`train.log`、`gradient_check.json`、`parameter_audit.json`。',
        '- `artifacts/dinov3_finetune/`：重新提取的微调特征，未混用冻结骨干缓存。',
        '- `runs/inference_finetune/`：独立推理结果和验收记录。',
        '- 本目录 `summary.json` 汇总所有指标与审计结果。','']
    (out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(dict(best_epoch=r['best_epoch'],test=t,pipeline=pipe['metrics']['test']),flush=True)


if __name__=='__main__':main()

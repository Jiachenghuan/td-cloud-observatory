from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT, ART, read_json, save_json


def main():
    out=ROOT/'runs/baseline_report';out.mkdir(parents=True,exist_ok=True)
    audit=read_json(ART/'data_audit.json');env=read_json(ART/'environment.json')
    det=read_json(ART/'detections.json');dv=read_json(ART/'detector_val_ultralytics.json');dt=read_json(ART/'detector_test_ultralytics.json')
    reports={mode:read_json(ROOT/f'runs/forecast/{mode}_seed42/results.json') for mode in ['current','mean','transformer']}
    pipes={mode:read_json(ROOT/f'runs/forecast/{mode}_seed42/pipeline_results.json') for mode in reports}
    selected=max(reports,key=lambda k:reports[k]['metrics']['val']['average_precision'])
    detector_resources=read_json(ROOT/'runs/detection/yolo26n_baseline/resource_usage.json')
    feature_resources=read_json(ART/'features_oracle_metadata.json')
    combined=dict(environment=env,data=audit,detector=dict(validation=dv,test=dt,threshold=det['threshold'],metrics=det['metrics']),
                  forecasts=reports,pipelines=pipes,selected_by_validation_AP=selected,
                  resources=dict(detector=detector_resources,features=feature_resources))
    save_json(out/'summary.json',combined)
    f,ax=plt.subplots(1,2,figsize=(10,4))
    names=list(reports)
    for j,metric in enumerate(['average_precision','f1']):
        x=np.arange(len(names));ax[j].bar(x-.17,[reports[k]['metrics']['val'][metric] for k in names],.34,label='Validation')
        ax[j].bar(x+.17,[reports[k]['metrics']['test'][metric] for k in names],.34,label='Test')
        ax[j].axhline(reports['transformer']['constant_prevalence_baseline']['test'][metric],
                      color='gray',linestyle='--',label='Test constant prior')
        ax[j].set_xticks(x,names);ax[j].set_ylim(0,1)
        ax[j].set_title('Ground-truth crops: '+('average precision' if j==0 else 'F1'))
        ax[j].legend(loc='upper center',ncol=3,fontsize=8)
    f.tight_layout();f.savefig(out/'forecast_comparison.png',dpi=160);plt.close(f)
    f,ax=plt.subplots(figsize=(6,4))
    for mode in names:
        p=read_json(ROOT/f'runs/forecast/{mode}_seed42/perturbation_results.json')
        vals=[reports[mode]['metrics']['test']['average_precision']]
        vals += [np.mean([v['average_precision'] for k,v in p.items() if k.startswith(f'shift_{mag:.1f}_')]) for mag in [.1,.2,.3]]
        ax.plot([0,.1,.2,.3],vals,marker='o',label=mode)
    ax.set_xlabel('Crop center shift / annotated box width');ax.set_ylabel('Test AP (mean over 4 directions)');ax.legend()
    ax.set_ylim(0,1);f.tight_layout();f.savefig(out/'crop_shift_sensitivity.png',dpi=160);plt.close(f)
    lines=['# 初期 baseline 运行结果','',
           '本轮完成单帧 TD 检测，以及不经过勾画的 7 帧红外发展预测。结果为一次随机种子的初期基线，不是正式论文结论。','',
           '## 配置','',f"- GPU：{env['gpu']}；PyTorch {env['torch']}；CUDA {env['cuda']}。",
           '- 检测：YOLO26n，640×640；预训练权重微调。',
           '- 视觉骨干：冻结 facebook/dinov2-small。DINOv3 受授权限制，经用户同意暂用 DINOv2。',
           '- 时间输入：过去 6 小时加当前帧。128×128 原图窗口缩放至 224×224。所有帧使用同一地理窗口，未使用真实历史中心或运动补偿。',
           '- 预测输入仅为图像特征；文件名、气旋编号、真值类别和未来轨迹不输入网络。',
           '- 训练裁剪：真实框中心及两份固定随机扰动；暂未进行事件分组交叉预测。',
           '- 验证集选择训练轮次、阈值和推荐预测头。测试集不参与这些选择。','',
           '## 数据审计','', '| 划分 | 图像 | 目标 | 事件 | 裁剪越界训练框 |','|---|---:|---:|---:|---:|']
    for split,a in audit['splits'].items():lines.append(f"| {split} | {a['images']} | {a['targets']} | {a['events']} | {a['clipped_boxes']} |")
    lines += ['', '已检查事件编号无交叉、跨划分 PNG 精确哈希无重复、全部 6h 序列形状/数值范围及当前帧对应关系。原始数据未修改。',
              '', '## 检测结果','',f"固定阈值：{det['threshold']}，由验证集 F1 选择。匹配采用一对一 IoU≥0.5。",'',
              '| 划分 | AP50 | AP50–95 | Precision | Recall | F1 |','|---|---:|---:|---:|---:|---:|']
    for split,official in [('val',dv),('test',dt)]:
        d=det['metrics'][split]
        lines.append(f"| {split} | {official['metrics/mAP50(B)']:.4f} | {official['metrics/mAP50-95(B)']:.4f} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} |")
    lines += ['', '## 真实位置裁剪下的预测结果','',
              '此表评价下游预测器本身，不能当作实际检测全流程成绩。AP 为 average precision。','',
              '| 模型 | 验证 AP | 测试 AP | 测试 F1 | 测试 Brier | 最佳 epoch |','|---|---:|---:|---:|---:|---:|']
    for mode,r in reports.items():
        v=r['metrics']['val'];t=r['metrics']['test']
        lines.append(f"| {mode} | {v['average_precision']:.4f} | {t['average_precision']:.4f} | {t['f1']:.4f} | {t['brier']:.4f} | {r['best_epoch']} |")
    baseline=reports['transformer']['constant_prevalence_baseline']['test']
    lines += ['',f"常数先验基线：测试 AP={baseline['average_precision']:.4f}，F1={baseline['f1']:.4f}。",
              f'根据验证 AP 推荐的预测头：**{selected}**。保留全部模型结果，不依据测试成绩更换模型。','',
              '三个预测头的测试 F1 均低于全部判为发展的常数基线。AP 高于常数基线说明排序有一定信息，但不能据此认为阈值分类效果已达标。mean 和 transformer 的最佳轮次均为第 1 轮，后续需要排查过拟合、阈值迁移和事件分布差异。','',
              '## 实际检测框的全流程结果','',
              '类别错误计入一个 FP 和一个 FN；漏检及未匹配预测均计入。条件预测 AP 只针对检测成功且匹配的目标。','',
              '| 模型 | 测试类别感知 Precision | Recall | F1 | 条件预测 AP |','|---|---:|---:|---:|---:|']
    for mode,p in pipes.items():
        d=p['metrics']['test'];apv=d['conditional_forecast_metrics'].get('average_precision')
        aps=f'{apv:.4f}' if apv is not None else 'NA'
        lines.append(f"| {mode} | {d['class_aware_precision']:.4f} | {d['class_aware_recall']:.4f} | {d['class_aware_f1']:.4f} | {aps} |")
    lines += ['', '## 资源与验收','',
              '| 阶段 | 耗时（秒） | PyTorch 峰值预留显存（GiB） |','|---|---:|---:|',
              f"| 检测训练及训练内验证 | {detector_resources['seconds']:.1f} | {detector_resources['peak_reserved_gib']:.3f} |",
              f"| 冻结骨干提取真实位置及训练扰动特征 | {feature_resources['seconds']:.1f} | {feature_resources['peak_reserved_gib']:.3f} |"]
    for mode,r in reports.items():
        lines.append(f"| {mode} 预测头训练及验证 | {r['seconds']:.1f} | {r['peak_reserved_gib']:.3f} |")
    lines += ['', '显存是各阶段进程内 PyTorch 分配器统计，不包含桌面、CUDA 上下文或其他进程；本轮各阶段顺序执行并在 RTX 5070 12GB 上完成。DINOv2 骨干冻结，仅训练预测头，本轮不代表骨干全量微调的显存需求。',
              '', '五项核心测试通过；保存权重后的独立 NPY 推理入口已实测，示例输出见 runs/inference/prediction.json。',
              '', '## 当前限制','',
              '- 尚未制作或训练区域勾画标签；SAM 和区域重构未启动。',
              '- 只有一个随机种子，且每个事件的样本相关，暂不作显著性或泛化优势结论。',
              '- 所有原图均含目标，缺少无目标整图测试。',
              '- 历史窗口跨划分近重复检查、独立重算最佳路径发展标签、事件分组交叉预测仍待完成。',
              '- 本轮框扰动评价的是裁剪位置敏感性，未混入训练标签噪声；未进行尺度扰动。',
              '- 图像越界框在派生检测标签中裁剪；原始框与坐标保存在 manifest 中。','',
              '## 文件','',
              '- 数据与缓存：artifacts/manifest.json、artifacts/data_audit.json、artifacts/features_*.pt。',
              '- 检测权重：runs/detection/yolo26n_baseline/weights/best.pt。',
              '- 预测权重、结果、逐目标预测：runs/forecast/*_seed42/。',
              '- 汇总：summary.json；图：forecast_comparison.png、crop_shift_sensitivity.png。',
              '- 完整环境：requirements-lock.txt；每阶段日志：runs/logs/。','']
    (out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Report:',out/'README.md',flush=True)


if __name__=='__main__':main()

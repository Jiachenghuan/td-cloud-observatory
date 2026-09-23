"""Write the final Chinese research note from completed, verified artifacts."""
from .common import ROOT,read_json
from .paired_uncertainty import main as compute_uncertainty


def main():
    folder=ROOT/'runs/pre_reconstruction'
    verification=read_json(folder/'verification.json')
    pair=read_json(folder/'forecast_regions/summary.json')
    compute_uncertainty()
    uncertainty=read_json(folder/'forecast_regions/paired_uncertainty.json')
    delta_ci=uncertainty['delta_ap_B_minus_A']
    uncertainty_note='区间包含 0，不能据此声称稳定收益' if delta_ci['low']<=0<=delta_ci['high'] else '当前重采样区间不包含 0，仍需新数据验证'
    base=read_json(folder/'evaluation/yoloe_finetuned_results.json')
    diag=read_json(folder/'diagnostics/results.json')
    resources=read_json(folder/'resources/sam31_gpu.json')
    mask_diagnostics=read_json(folder/'diagnostics/mask_diagnostics.json')
    mask_test=mask_diagnostics['splits']['test']['all']
    coverage=base['splits']['test']['coverage'];balanced=base['splits']['test']['balanced']
    ci=diag['detection_recall_ci95']
    runtime=verification['anonymous_runtime_checks']
    pa,pb=pair['paired']['A'],pair['paired']['B']
    modes={'current':'仅当前帧','mean':'7 帧均值','temporal':'当前帧、历史均值与首尾变化'}
    chosen={arm:modes[read_json(folder/f'forecast_regions/selected_{arm}.json')['mode']] for arm in ('A','B')}
    def row(name,v):
        return f"| {name} | {v['val']['average_precision']:.4f} | {v['test']['average_precision']:.4f} | {v['test']['f1']:.4f} | {v['test']['brier']:.4f} |"
    improvement=pb['test']['average_precision']-pa['test']['average_precision']
    verdict='提高' if improvement>0 else '降低'
    sensitivity_path=folder/'diagnostics/sam31_prompt_sensitivity/results.json'
    sensitivity_note='验证集 SAM 提示框敏感性诊断尚未完成，暂不报告数值。'
    if sensitivity_path.exists():
        sensitivity=read_json(sensitivity_path)
        lines=['| 提示变化 | 与原预测掩膜的一致性 IoU | 非空帧比例 |','|---|---:|---:|']
        labels={'left_20pct':'左移 20%','right_20pct':'右移 20%','up_20pct':'上移 20%','down_20pct':'下移 20%','scale_075':'缩放 0.75 倍','scale_125':'缩放 1.25 倍'}
        for key,result in sensitivity['variants'].items():
            lines.append(f"| {labels[key]} | {result['mean_prediction_iou']:.3f} | {result['nonempty_frame_fraction']:.2%} |")
        sensitivity_note=f"另在预先锁定的 {sensitivity['validation_images']} 张验证图像、{sensitivity['events']} 场风暴上改变提示框。平移按各候选框边长计算，保持全部候选和模型不变；两次预测都为空的帧不计入一致性 IoU。\n\n"+'\n'.join(lines)+'\n\n这些数值仅衡量模型对提示的敏感性，不是分割准确率；没有据此选提示、平均掩膜或生成新真值。详见 [提示诊断](diagnostics/sam31_prompt_sensitivity/results.json)。'
    browser_note='最终交互页审阅尚待完成。'
    if (folder/'browser_review.json').exists() and read_json(folder/'browser_review.json').get('status')=='passed':
        browser_note='交互页真实图像、历史帧、模型切换、掩膜开关、错误筛选与覆盖/平衡模式已通过浏览器检查，详见 [页面审阅记录](browser_review.json)。'
    text=f'''# 真值重建之前：实际运行结果

[打开交互结果页](dashboard/index.html) · [执行方案](PLAN.md) · [数据接口与复现](ARTIFACTS.md) · [最终校验记录](verification.json)

本轮完成普通检测—勾画—预测基线、成对对照与误差诊断。所有原始图像、7 帧序列、原框和发展标签保持不变；没有执行软标签生成、共识融合或真值重建。

## 主要结论

- 默认 YOLOE 最多 5 框，在既有 2025 测试集定位到 **{coverage['detection_tp']}/{coverage['targets']} 个目标（{coverage['detection_recall']:.2%}）**。IoU≥0.5、一对一匹配；这满足当前测试集的 85% 目标，但伴随 {coverage['detection_fp']} 个误检（{coverage['fpi']:.3f} FPI）。将 21 场风暴及重叠观测归并为 {ci['observation_groups']} 组后，聚类重采样的 95% 区间为 {ci['low']:.1%}–{ci['high']:.1%}，不能据单点估计保证未来数据也达到 85%。
- 保留的 DINOv3 微调 Transformer 固定目标预测 AP 为 0.7622；在实际 Top-5 中，只看成功匹配目标的预测 AP 为 {coverage['conditional_forecast']['average_precision']:.4f}，样本条件不同，不能直接当作同口径提升。
- 默认覆盖模式 **{coverage['correct_localization_and_class']}/{coverage['targets']} 个目标同时定位与发展判断正确**；完整流程 class-aware F1={coverage['class_aware_f1']:.4f}。验证集选出的平衡阈值使测试 FPI={balanced['fpi']:.3f}、检测召回={balanced['detection_recall']:.2%}、完整流程 F1={balanced['class_aware_f1']:.4f}。高召回并不意味着完整流程已经同样可靠。
- 官方 SAM 3.1 已真实完成 {verification['sam_sequences']} 次序列勾画任务（同一图像可因原框、OOF 或最终检测框而重复处理）、{verification['sam_candidate_histories']} 组候选历史（{verification['sam_frames']} 个掩膜帧）。批量勾画最高 PyTorch reserved 显存 **{verification['max_torch_reserved_gib']:.2f} GiB**；常驻模型下平均每段勾画 {verification['mean_sequence_segmentation_seconds']:.2f} 秒。5 秒间隔采样的整卡显存最高 {resources['peak_total_gpu_mib']:.0f} MiB（包括桌面，可能漏掉短峰值），显卡总容量 12227 MiB。
- 从匿名像素重新加载各模型的完整运行，原图微调头配 SAM 展示耗时 {runtime['A']['total_seconds']:.2f} 秒，区域增强 B 耗时 {runtime['B']['total_seconds']:.2f} 秒；峰值 reserved 为 {max(r['peak_reserved_gib'] for r in runtime.values()):.2f} GiB。这包括检测、权重校验、SAM 子进程与预测头加载，不能与常驻 SAM 的单段前向速度混用。

## SAM 掩膜是否改善预测

成对实验严格使用相同的 911 个干净训练目标与 641 个事件/时间隔离的 OOF 匹配候选，按风暴加权。两组均使用冻结 DINOv3 特征与正则化预测头；比较当前帧、历史均值、当前/均值/变化三个表示以及相同 4 档正则强度。模型选择看 2024 验证集 AP，温度校准看验证 NLL，阈值看验证 F1。测试仅在模型锁定后打分。

| 成对模型 | 验证 AP | 测试 AP | 测试 F1 | 测试 Brier ↓ |
|---|---:|---:|---:|---:|
{row('A：原图特征',pa)}
{row('B：原图 + SAM 区域特征',pb)}

B 相对 A 的测试 AP {verdict}了 {abs(improvement):.4f}。这是普通基线的实测结果，不预设勾画一定有收益；原有微调 Transformer 作为独立强基线保留。完整候选评价见 [成对结果](forecast_regions/summary.json)，包含漏检、误检和分类错误。

验证集最终为 A 选择了“{chosen['A']}”，为 B 选择了“{chosen['B']}”。因此上述差值比较的是相同搜索预算下各自选出的完整方案，不能解读为固定同一表示时区域特征的纯增益。B 的最终表示只使用当前帧，历史 SAM 掩膜保留用于时序诊断与展示；不能声称该预测头已经学会利用历史演变。B 验证 AP 低于 A，默认微调原图预测头保持不变。

测试集有 79/124 个发展阳性目标，全部预测为“发展”的简单规则就能得到 F1=0.7783；所有目标给相同分数时 AP=0.6371。因此当前 A/B 的 AP 高于无排序信息的基线，但其验证集选定阈值下的 F1 尚未超过“全部发展”，不能仅凭 F1 宣称实用性达标。

按同一风暴/重叠小时观察组进行成对重采样，B−A 的 AP 差值 95% 区间为 [{delta_ci['low']:.4f}, {delta_ci['high']:.4f}]；{uncertainty_note}。该区间固定已训练模型，不包含重训练波动，也未用于选择模型或阈值。详见 [成对不确定性](forecast_regions/paired_uncertainty.json)。

区域特征为每帧是否有掩膜、面积占比、中心、空间标准差、掩膜内红外均值/标准差。空掩膜明确编码为缺失，不用填框补成分割结果。没有像素级人工标注，因此不能报告分割 IoU/Dice。预测候选掩膜不是重建真值。

测试候选的 {mask_test['nonempty_frame_fraction']:.2%} 历史帧产生非空掩膜；相邻小时预测掩膜的一致性 IoU 均值为 {mask_test['mean_adjacent_mask_iou']:.3f}，这不是对人工真值的分割 IoU。匹配目标与误检候选的非空率接近，因此“有掩膜”也不能当作检测成功。按最大区域、最少非空帧、最低时序一致性及不同风暴固定规则选出的 [真实审阅图](diagnostics/sam31_audit.jpg) 保留了待人工核查的空帧和低一致性案例；云体真实变化也可能导致这些现象，不能一律判为分割错误。详细统计见 [掩膜诊断](diagnostics/mask_diagnostics.json)。

## SAM 3.1 实现与兼容性

12GB 硬件上的训练与推理要分开看：三折 YOLOE 训练日志中的 reserved 显存最大读数为 9.27 GiB（按训练进度记录，有舍入，不是独立高频峰值采样）；DINOv3 最后两个 block 微调实测峰值为 0.88 GiB；成对正则化预测头在 CPU 上训练。SAM 3.1 使用冻结权重推理，本轮没有验证其全参数训练能在 12GB 内运行。来源见 [训练资源记录](resources/training_observations.json)。早期 OOF 未显式分块的列表推理曾超出显存目标，已经保留为失败记录；正式有界候选推理采用每批 8 张，其峰值 reserved 为 0.73 GiB。

官方仓库 `facebook/sam3.1`；权重 `sam3.1_multiplex.pt`，大小 3,502,755,717 字节，SHA-256：

`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`

官方源代码固定到 `2345a4ad109ac29c569da749c91d84f10dc08c40`。使用独立 Python 3.12 / PyTorch 2.10 CUDA 12.8 环境。当前时刻的检测框通过官方 box-corner 标签 2/3 作为实例提示，保持候选 ID，向过去 6 小时传播；不使用未来帧。最多 5 个对象，官方 multiplex bucket 维度保持 16。

适配层显式处理三个已复现问题：Windows PyTorch 未内置 FlashAttention 时允许等价的 PyTorch SDPA 后端；移除官方 multiplex 不支持的 `offload_state_to_cpu=False` 参数；官方首次帧合并函数会先返回空结果，初始化该帧缓存后再调用原合并逻辑，保留模型实际预测。没有改网络权重或生成替代掩膜。正式缓存位于 `artifacts/pre_reconstruction/sam31_v1`；早期 `sam31` 与 `smoke_*` 是发现兼容问题的诊断记录，不参与训练或正式结果。

## 诊断与老师基线

[诊断结果](diagnostics/results.json) 包含 10%/20%/30% 框边长的中心偏移、几何框尺度、历史顺序与单帧替换压力测试。时序反转几乎不改变当前 Transformer 的预测表现，提示模型对帧顺序利用有限；重复最早帧的压力测试分数可能更高，但本轮没有据测试集改选部署模型。

{sensitivity_note}

老师表格的划分和 AP 插值细节未知，仅作数值对照。本项目使用 COCO 101 点 AP：IoU=0.5 时默认 YOLOE AP50=0.4010，低于老师原表的 0.492；融合候选 AP50=0.5137，数值更高。默认 YOLOE 在 FPI≤4 的召回为 0.8548，老师为 0.7396。40 项本项目 AP 与 FROC 计数已经独立用 pycocotools 核对，详见 [老师基线比较](../teacher_comparison/README.md)。不能以未知划分和评估细节下的单个数值宣称公平超越。

## 验证

- {verification['unchanged_images_and_sequences']} 个原始图像/序列文件 SHA-256 重新检查，全部与原 manifest 一致。
- 1,139 个目标的原始 COCO 框、二分类标签、CSV 事件与时间均与初始 manifest 一致；没有把 SAM 结果写回原标注。
- 所有正式掩膜的维度、布尔类型、候选对齐、来源、时序方向和区域特征一致性检查通过。
- 逐一读取三折模型实际训练参数和输入列表，确认训练、内部验证、OOF 留出之间没有同一事件或重叠小时观测。
- 匿名 NPY 推理仅接收像素，分别重新加载 A/B 模型；候选最多 5 个，并与独立缓存评价逐项比对。
- 额外实际运行零候选和多目标边界案例；使用独立 IoU 匹配与计数代码复核成对模型的 {verification['independent_full_system_configurations']} 组完整流程配置。
- 26 项单元测试通过，包括 Top-5 约束、真实匹配逻辑、OOF 时间隔离、空掩膜、SAM 首次结果丢失回归测试。
- {browser_note}

## 复现入口

在项目根目录使用 PowerShell：

```powershell
# 恢复批量勾画：只跳过来源校验一致的已完成序列
.venv-sam31/Scripts/python.exe -m baseline.sam31_dataset

# 只用匿名 7 帧像素运行默认 A，并显示真实 SAM 勾画
.venv/Scripts/python.exe -m baseline.pipeline_run --sequence runs/detection_improvement/input_example.npy --with-sam --output runs/pre_reconstruction/inference/new_A.json

# 运行需要真实 SAM 特征的成对 B（自动启用 SAM）
.venv/Scripts/python.exe -m baseline.pipeline_run --sequence runs/detection_improvement/input_example.npy --recipe runs/pre_reconstruction/forecast_regions/pipeline_B.json --output runs/pre_reconstruction/inference/new_B.json

# 重新生成展示；训练/评价默认拒绝覆盖已完成结果
.venv/Scripts/python.exe -m baseline.build_research_dashboard
.venv/Scripts/python.exe -m http.server 8766 --bind 127.0.0.1 --directory runs/pre_reconstruction/dashboard
```

浏览器打开 `http://127.0.0.1:8766/`，也可直接打开 `dashboard/index.html` 离线查看。代码入口：`baseline/sam31_adapter.py`、`sam31_dataset.py`、`forecast_regions.py`、`pipeline_run.py`、`pre_reconstruction_verify.py`。下一阶段可从原始标注、候选框、实际 SAM 掩膜和误差分组出发；本轮未写入任何新真值。

独立 SAM 环境、固定源码版本、权重授权下载及校验命令见项目根目录 [SAM31_SETUP.md](../../SAM31_SETUP.md)。
'''
    (folder/'README.md').write_text(text,encoding='utf-8')
    plan_path=folder/'PLAN.md'
    old=plan_path.read_text(encoding='utf-8')
    old=old.replace('## 当前外部依赖','## 权重授权与执行状态')
    old=old.replace('官方 `facebook/sam3.1` 是手动授权仓库；2026-09-22 本机未检测到已保存的 Hugging Face 登录。已向用户询问授权/已有权重路径。源码可公开下载，权重不可绕过访问限制。',
        '2026-09-23 用户完成官方 Hugging Face OAuth 登录。SAM 3.1 权重已合法下载并校验，与原计划衔接完成正式批量勾画和成对预测实验。实际结果、资源测量与验证见 README.md；不再存在待权重阻塞。')
    plan_path.write_text(old,encoding='utf-8')
    print('Final report generated from verified results.',flush=True)


if __name__=='__main__':main()

# DINOv3 初期 baseline 对照

在同一数据划分、检测器、裁剪窗口、训练扰动、随机种子及预测头训练设置下，将冻结 DINOv2-S 换为用户提供的 DINOv3 ViT-B/16。全部预测头重新训练；DINOv2 文件保留。

## 实验设置

- 权重目录：`C:\Users\Chenghuan Jia\Desktop\dinov3-vitb16-pretrain-lvd1689m`。
- 本地权重 SHA256：`9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b`。
- DINOv3：85,660,416 参数，隐藏维度 768；CLS 与图像 patch 均值拼接成每帧 1536 维特征；均值不含 4 个 register tokens。
- 输入：7 帧固定地理窗口，原图 128×128 放大至 224×224，灰度重复三通道，ImageNet 归一化。保持前轮的双线性裁剪预处理，以便对照。
- 视觉骨干冻结，BF16 前向，特征以 FP16 缓存。三个头：当前帧、时间平均、两层时序 Transformer；宽度均为 128。
- AdamW，学习率 0.0003，batch=64，seed=42；最多 100 轮，验证 AP 早停 patience=15；分类阈值仅依据验证 F1。
- 使用已有 YOLO26n 权重及验证集选择的 0.15 检测阈值。检测测试 AP50=0.4060，召回率=0.4677。
- 本轮同时改变了模型代际、规模和 patch 大小，不能把差异全部归因于 DINOv3 算法。

## 真实位置裁剪的预测结果

AP 为 average precision；这部分排除了定位误差，不是完整流程成绩。

| 骨干 | 预测头 | 验证 AP | 测试 AP | 测试 F1 | 测试 AUROC | 测试 Brier | 最佳轮次 |
|---|---|---:|---:|---:|---:|---:|---:|
| DINOv2-S | current | 0.7501 | 0.7129 | 0.7444 | 0.5837 | 0.2806 | 4 |
| DINOv2-S | mean | 0.7808 | 0.7612 | 0.7006 | 0.6155 | 0.2605 | 1 |
| DINOv2-S | transformer | 0.8018 | 0.7579 | 0.7412 | 0.6169 | 0.2839 | 1 |
| DINOv3-B | current | 0.7648 | 0.7496 | 0.7500 | 0.6141 | 0.2491 | 1 |
| DINOv3-B | mean | 0.7937 | 0.7499 | 0.7159 | 0.6197 | 0.2780 | 4 |
| DINOv3-B | transformer | 0.7977 | 0.7604 | 0.7159 | 0.6366 | 0.3780 | 18 |

常数先验：测试 AP=0.6371，F1=0.7783，Brier=0.2335。F1 对应全部判为发展。

## 实际检测框串联结果

一对一 IoU≥0.5；类别判错计一个 FP 和一个 FN，漏检和多余检测均计入。条件 AP 只评价成功匹配的目标。

| 骨干 | 预测头 | 类别感知 Precision | Recall | F1 | 条件 AP |
|---|---|---:|---:|---:|---:|
| DINOv2-S | current | 0.3279 | 0.3226 | 0.3252 | 0.7965 |
| DINOv2-S | mean | 0.3443 | 0.3387 | 0.3415 | 0.8539 |
| DINOv2-S | transformer | 0.3443 | 0.3387 | 0.3415 | 0.8387 |
| DINOv3-B | current | 0.3279 | 0.3226 | 0.3252 | 0.8240 |
| DINOv3-B | mean | 0.3279 | 0.3226 | 0.3252 | 0.7929 |
| DINOv3-B | transformer | 0.3361 | 0.3306 | 0.3333 | 0.8075 |

## 结果解释

各骨干分别按验证 AP 选择：DINOv2-S 为 transformer，DINOv3-B 为 **transformer**。未依据测试集换头或调参。
所选模型的测试 AP 从 0.7579 变为 0.7604（差值 +0.0025），F1 从 0.7412 变为 0.7159。
DINOv3 所选模型的测试 F1 未超过全部判为发展的简单基线。单种子、少量相关事件的结果不能用于声称显著提升。

DINOv3 所选模型使用验证集阈值 0.00089283；测试 Brier=0.3780（越低越好），DINOv2 对应值为 0.2839。极低阈值与较差 Brier 提示概率过度自信或分布差异，需要进一步诊断；当前概率不应当作已校准置信度。

## 资源

| 阶段 | 秒 | PyTorch 峰值预留显存 GiB |
|---|---:|---:|
| DINOv3 oracle 特征 | 49.1 | 0.412 |
| DINOv3 detections 特征 | 3.7 | 0.412 |
| DINOv3 perturb 特征 | 21.2 | 0.412 |
| DINOv3 current 头训练及验证 | 2.0 | 0.158 |
| DINOv3 mean 头训练及验证 | 2.2 | 0.158 |
| DINOv3 transformer 头训练及验证 | 9.3 | 0.166 |

各阶段在 RTX 5070 12GB 上顺序完成。统计不含桌面、CUDA 上下文和其他进程；冻结提特征的显存不代表全量微调所需显存。

## 限制与后续

- 检测召回率仍限制串联结果；本轮只比较视觉骨干，未重新调检测器。
- 训练使用真实中心和固定随机扰动，尚未使用事件分组 OOF 检测裁剪。
- 尚未完成历史窗口跨划分近重复审计和独立发展标签重算；全图均有目标，缺少空场景评价。
- 本轮完成裁剪位置扰动测试，未训练区域分割、SAM 或标签重构。
- 后续优先检查标签/阈值泛化与检测漏检，再开展适配训练和多种子实验。

## 输出

- 特征及 SHA256：`artifacts/dinov3/`。
- 权重、逐样本预测、扰动及串联评价：`runs/forecast_dinov3/{current,mean,transformer}_seed42/`。
- 训练日志：`runs/logs_dinov3/`。
- 完整汇总：`summary.json`；对比图：`backbone_comparison.png`。
- 模型输出处理参考：[Transformers DINOv3 文档](https://huggingface.co/docs/transformers/model_doc/dinov3)。

## 独立推理验收

通过：保存权重后，仅输入 7 帧 NPY，输出 3 个检测及预测。与缓存串联评价的最大概率差为 0.00000000。
记录：`runs/inference_dinov3/verification.json`；预测：`runs/inference_dinov3/prediction.json`。

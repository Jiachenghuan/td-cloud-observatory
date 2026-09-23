# Top-5 检测进度与可复现结果

用户约束：**每张图最多 5 个输出框**。成功判定保持 **IoU≥0.5、一对一匹配**，不改测试标签、不通过超出框数预算计分。

可运行配置：`runs/yoloe_top5/locked_recipe.json`。当前已有测试集上的目标召回率为 **85.48%（106/124）**，验证集为 **74.04%（77/104）**。这两个年份的差异必须同时报告，不能声称未知场景稳定达到 85%。

结论：在当前测试集上达到 85% 数值目标的可运行方案是**原始 YOLOE 权重 + 用户指定的 Top-5 工作点**。本轮新增训练与融合方案尚未同时在验证集和测试集达到 85%；验证集最优的辅助 DINO 融合为 89.42%，测试集仅 82.26%。不将它替换为默认方案，也不把重新训练描述为已经带来稳定提升。

## 全部已经运行的测试结果

| 方法 | 验证集 Recall@5 | 测试集 Recall@5 |
|---|---:|---:|
| Original YOLOE / Top5 | 74.04% (77/104) | 85.48% (106/124) |
| Frozen DINO + detector fusion | 87.50% (91/104) | 82.26% (102/124) |
| Additional tracks / YOLOE | 86.54% (90/104) | 78.23% (97/124) |
| Auxiliary DINO fusion | 89.42% (93/104) | 82.26% (102/124) |


![全部已评估方法的对照](recall_comparison.png)

原始 YOLOE 的权重在此前基线训练中由验证集 AP 选择；Top-5 框数由用户指定，conf=0.001 沿用原保存预测的候选下限。它达到的 85% 是 Top-5 候选覆盖表现，不能包装为后续新增训练方案带来的提升。原始 F1 工作点和 Top-5 工作点的框数、误报代价不同。

2025 年测试集已在原基线和后续实验中反复评估。表内后续结果属于既有留出集上的重复评估，不是新的盲测；所有训练和参数比较使用训练/验证集，未根据测试漏检个例调整标签、坐标或阈值。后续若需无偏的最终推广结论，应使用新的年份/事件数据。

继续保留原基线的工程决定参考了这些留出结果，因此不能把默认方案的选择过程当作完全未接触测试集；85.48% 仅描述这份固定数据上的观测表现。

## 输出代价与实际运行

推荐配置实际最多输出 5 个框，平均 4.98 个框/图；每图所有标注目标都命中的比例为 85.12%。候选精度为 17.58%，平均 4.11 个框/图未匹配标注目标。当前数据全部有目标，不能据此推算空场景误报率。

推理中位耗时 13.4 ms/图，不含加载权重和读取文件。按风暴事件重采样得到的探索性 95% 区间为 76.9%–93.7%，仅 21 个事件，不能将观测到的 85% 理解为总体保证。

```powershell
# 只进行检测，输入像素，不输入经纬度或真值框
.venv/Scripts/python.exe -X utf8 -m baseline.proposal_detector --sequence '实际输入.npy' --recipe 'runs/yoloe_top5/locked_recipe.json' --output 'runs/detection_improvement/example.json'

# 接上已训练的发展预测头；每图仍最多 5 个目标
.venv/Scripts/python.exe -X utf8 -m baseline.infer --sequence '实际输入.npy' --proposal-recipe 'runs/yoloe_top5/locked_recipe.json' --head 'runs/finetune_dinov3/transformer_seed42/best.pt' --output 'runs/detection_improvement/example_forecast.json'
```

第二条命令只说明接口已接通，新的 Top-5 工作点上的发展预测端到端分数尚未重新评估，不能沿用旧阈值流程的分数。

## 已完成的数据核查

- 全部 1139 个目标的经纬度与最佳路径记录一致。
- 各年份划分的历史时间窗没有交叉，没有历史帧精确重复跨越划分；并未证明所有视觉近重复都不存在。
- 5 个训练框在左边界有约 0.9–3.7 像素中心偏差。原始文件和验证、测试框没有修改，也没有删除困难样本。
- 训练时刻还有 44 个额外 TD、445 个更强气旋中心记录。已生成辅助训练标签：955 个 TD、445 个强气旋，强气旋单列一类。投影沿用经核验的坐标映射；标签来源保存在 `artifacts/yolo_multitrack/provenance.json`。这些额外记录未加入评测真值，也不作为推理输入。
- 时序版本将 T、T−3h、T−6h 的灰度图作为三个通道；验证标签逐字节复制原标签。

## 实验记录与限制

- Frozen DINO center：验证集 75.96%，训练峰值保留显存 0.46 GiB。
- Translation augmentation：验证集 71.15%，训练峰值保留显存 0.48 GiB。
- Second random seed：验证集 75.00%，训练峰值保留显存 0.46 GiB。
- Last-two-block fine-tuning：验证集 72.12%，训练峰值保留显存 1.56 GiB。
- Local center refinement：验证集 83.65%，训练峰值保留显存 0.42 GiB。
- Two-class auxiliary centers：验证集 75.96%，训练峰值保留显存 0.54 GiB。
- Temporal YOLOE：训练期验证集最高 81.73%，未优于已选方案，因此未评估测试集。

还比较了多尺度、单对多/单对一检测分支、多帧候选、排名融合及光流对齐。光流没有提高验证集最优分数，因此未加入可运行默认方案。训练与验证曲线显示明显过拟合，单纯增加训练轮次并不持续改善效果。

![验证集训练曲线](training_recall.png)

主要选择记录：`artifacts/proposals/validation_search.json`（320 组）、每个 `runs/dense_center*/fusion_search.json`（各 84 组）、`runs/local_refiner/resources.json`（120 组局部修正设置/轮次）、`artifacts/multitrack_fusion/selection.json`（136 组）。这种广泛比较带来验证选择偏差，完整记录予以保留。

辅助标注 YOLOE 的训练显存峰值约 3.17 GiB；DINOv3 末两层微调峰值约 1.56 GiB，均已在 RTX 5070 12GB 上实际运行。数值是 PyTorch 进程保留显存，不包括桌面和其他进程。

## 参考依据

- [COCO 官方评估](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)：本项目固定 IoU 的 Recall@5 与 COCO 多阈值 AR 区分报告。
- [DINOv3 官方代码](https://github.com/facebookresearch/dinov3)、[CenterNet](https://arxiv.org/abs/1904.07850)：稠密特征与中心热图路线，代码不是对原论文的完整复现。
- [TCLNet](https://arxiv.org/abs/2010.01282)、资料库中的 OFMAD-TC、SIMMKD 及低强度气旋中心定位论文：用于判断固定地理邻域标注和时序线索的意义。
- [OpenCV 光流文档](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)：像素运动对齐实现；其亮度一致性假设在变化云系上有局限。

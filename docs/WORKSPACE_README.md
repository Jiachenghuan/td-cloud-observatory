# 随机信号分析：检测、勾画与发展预测

当前推进飞书路线中真值重建之前的阶段：红外 TD 检测、SAM 3.1 时序勾画、原图与区域特征的 24h 发展预测，以及误差诊断。

最新入口：[交互结果页](runs/pre_reconstruction/dashboard/index.html) · [研究报告与完成状态](runs/pre_reconstruction/README.md) · [执行方案](runs/pre_reconstruction/PLAN.md) · [SAM 3.1 环境复现](SAM31_SETUP.md)。官方 SAM 3.1 已完成正式批量勾画，成对 A/B 实验和完整流程验证均已完成；验证集提示敏感性和交互页面审阅也已完成，完整数字与限制见研究报告。没有执行真值重建。

最初基线选用 YOLO26n 和冻结 DINOv2-S，随后接入用户提供的 DINOv3 和 YOLOE。下面保留各历史阶段的命令和结果。当前统一推理入口为：

```powershell
& '.venv/Scripts/python.exe' -m baseline.pipeline_run --sequence '实际输入.npy' --with-sam --output 'runs/pre_reconstruction/inference/new_prediction.json'
```

默认微调预测头只使用原图，SAM 掩膜会另外输出；成对 B 使用真实掩膜特征，可用研究报告中的专用 recipe 运行。测试 AP 为 A 0.7686、B 0.7712；收益区间包含 0，且 B 验证 AP 更低，默认预测头保持不变。掩膜来自冻结 SAM 推理，本项目未进行 SAM 全参数训练。

## 最新检测约束：最多 Top-5

所有实际推理入口均限制每张图最多 5 个框，命中标准保持 IoU≥0.5。当前可运行的原始 YOLOE Top-5 配置在测试集命中 **106/124（85.48%）**，验证集为 **77/104（74.04%）**。后续最高验证分数的辅助 DINO 融合为 89.42%，测试集只有 82.26%，未替换默认方案；不能声称跨年份稳定达到 85%。

完整数据核查、全部测试结果、未成功的训练尝试和误报代价见 [检测实验报告](runs/detection_improvement/README.md)。原模型权重由此前验证 AP 选择，Top-5 由用户指定；85.48% 是候选召回结果，不是新增训练稳定提升的证明。测试集已重复使用，后续结果不属于新的盲测。

```powershell
& '.venv/Scripts/python.exe' -X utf8 -m baseline.proposal_detector --sequence '实际输入.npy' --output 'runs/detection_improvement/prediction.json'
```

默认检测配置是 `runs/yoloe_top5/locked_recipe.json`。该工作点的完整预测评价现已保存在 `runs/pre_reconstruction/evaluation/`；包含所有漏检、误检及发展判断错误。历史 `baseline.infer` 入口仍可通过 `--proposal-recipe 'runs/yoloe_top5/locked_recipe.json'` 使用此检测配置。原始数据和原评测标签保留不变，附加最佳路径标签只用于此前的派生训练实验。

## DINOv3 对照实验

现已接入用户提供的本地 DINOv3 ViT-B/16，冻结骨干重新提取特征并训练三个预测头。DINOv2 原有结果保留；检测器复用，数据划分和训练协议保持一致。

```powershell
& '.venv/Scripts/python.exe' -X utf8 -u scripts/run_dinov3.py --model 'C:\Users\Chenghuan Jia\Desktop\dinov3-vitb16-pretrain-lvd1689m'
```

以上命令用于首次运行；已有模型时会拒绝覆盖。使用 `--from-stage N` 继续指定阶段（0 测试，1–3 特征，4–6 预测头，7–9 串联评价，10 报告，11 独立推理验收，12 更新报告）。

结果在 `runs/dinov3_report/README.md`；预测头在 `runs/forecast_dinov3/`，特征缓存位于 `artifacts/dinov3/`。本地权重保留在用户给出的目录，缓存和模型记录 SHA256；移动或替换权重后需同步配置，不能混用旧特征。

独立推理时用 `--head 'runs/forecast_dinov3/<模式>_seed42/best.pt'` 指定模型，并用 `--output 'runs/inference_dinov3/prediction.json'` 单独保存结果。模式按报告中的验证 AP 选择。

## YOLOE 检测对照

使用 YOLOE-26s 纯检测 YAML 加载同规模官方分割预训练权重的匹配部分，通过官方 `YOLOEPETrainer` 将 `tropical depression` 文本嵌入融合进分类头，然后用现有单类别框标注监督训练。该实验不需要分割掩码，输出为固定类别检测框。

```powershell
& '.venv/Scripts/python.exe' -m pip install -r requirements-yoloe.txt
& '.venv/Scripts/python.exe' -X utf8 -u scripts/download_yoloe.py
& '.venv/Scripts/python.exe' -X utf8 -u -m baseline.train_yoloe
& '.venv/Scripts/python.exe' -X utf8 -u scripts/evaluate_yoloe.py
```

已有实验目录时拒绝覆盖。训练结果在 `runs/detection/yoloe26s_baseline/`，综合对比在 `runs/yoloe_report/README.md`。YOLOE 为 s 规模，旧 YOLO26 为 n 规模，不是等参数量对照。小样本检查单独保存在 `yoloe26s_smoke`，不能当作正式结果。

评价阶段可用 `--from-stage N` 继续：0 检测评价，1–3 冻结 DINOv3 串联与推理验证，4–6 微调 DINOv3 串联与推理验证，7 汇总。

YOLOE 加冻结 DINOv3 的独立推理示例：

```powershell
& '.venv/Scripts/python.exe' -X utf8 -m baseline.infer --sequence 'data/Multiple_frames_6h/test/images/实际样本名.npy' --detector 'runs/detection/yoloe26s_baseline/weights/best.pt' --detections-config 'artifacts/yoloe/detections.json' --head 'runs/forecast_dinov3/transformer_seed42/best.pt' --output 'runs/inference_yoloe/prediction.json'
```

检测阈值配置必须与检测权重配套；不能把原 YOLO26n 的阈值默认为新模型阈值。所有下游分类权重和分类阈值保持原值，重新提取新检测框的特征。

## 环境与执行

微调 DINOv3 最后两个 block 和最终 LayerNorm，并联合训练时序头：

```powershell
& '.venv/Scripts/python.exe' -X utf8 -u -m baseline.finetune
& '.venv/Scripts/python.exe' -X utf8 -u scripts/evaluate_finetune.py
```

首次训练前会检查真实图像上的骨干梯度、参数更新和冻结部分。默认 microbatch=4、梯度累积=8、骨干学习率 5e-6、头学习率 1e-4，使用 BF16 和梯度检查点。已存在 `training_best.pt` 时拒绝覆盖；如需新实验，用 `--output` 指定新的训练目录。当前 `evaluate_finetune.py` 汇总默认实验目录。

训练及微调骨干保存在 `runs/finetune_dinov3/transformer_seed42/`，汇总在 `runs/finetune_report/README.md`。后续阶段可用 `scripts/evaluate_finetune.py --from-stage N` 继续（0 权重审计，1–3 特征重提取，4 串联评价，5 独立推理验收，6 报告）。`last.pt` 是训练快照，当前训练入口不提供自动断点恢复。

使用微调模型推理：

```powershell
& '.venv/Scripts/python.exe' -X utf8 -m baseline.infer --sequence 'data/Multiple_frames_6h/test/images/实际样本名.npy' --head 'runs/finetune_dinov3/transformer_seed42/best.pt' --output 'runs/inference_finetune/prediction.json'
```

本项目使用独立 `.venv`，Python 3.11，PyTorch 2.10.0 / torchvision 0.25.0 CUDA 12.8。
最终安装版本以 `requirements-lock.txt` 为准。

```powershell
& '.venv/Scripts/python.exe' -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
& '.venv/Scripts/python.exe' -m pip install -r requirements.txt
& '.venv/Scripts/python.exe' -X utf8 scripts/download_dinov2.py
& '.venv/Scripts/python.exe' -X utf8 -u scripts/run_baseline.py
```

训练流程按阶段顺序执行，避免多个模型争用单卡。日志位于 `runs/logs`。某阶段失败后，确认原因并使用 `--from-stage N` 从对应阶段继续。已存在的预测模型不会被静默覆盖。

检测训练中断可使用：

```powershell
& '.venv/Scripts/python.exe' -m baseline.train_detector --resume runs/detection/yolo26n_baseline/weights/last.pt
```

只输入一个 7 帧 NPY 文件的实际推理，不读取真实中心或发展标签：

```powershell
& '.venv/Scripts/python.exe' -m baseline.infer --sequence 'data/Multiple_frames_6h/test/images/实际样本名.npy'
```

默认结果写入 `runs/inference/prediction.json`。可用 `--head` 指定其他已训练的预测头。

## 数据约定

- 原始 `data` 只读。YOLO 数据目录在 `artifacts/yolo`；图片使用硬链接或副本，标签重新生成。不要编辑派生目录中的硬链接图片。
- 以 COCO 的原始坐标为参考，跨边界检测框裁剪到图内；原始坐标另存。
- 发展类别统一成 0=not_exceed_td，1=exceed_td。COCO 中的 1/2 映射为 0/1。
- NPY 为 `[T,T−1,…,T−6]`；预测器按从过去到当前排列。
- 固定原图 128 像素窗口缩放至 224，灰度复制三通道，ImageNet 归一化。
- 训练使用真值位置加两份固定随机框扰动。验证、测试分别报告真值裁剪与实际检测输出，不把前者视为全流程结果。
- 验证集负责选择 checkpoint 和阈值。测试集仅执行冻结设置的评估。
- 当前版本没有 OOF 检测裁剪、没有历史运动补偿；未来正式实验需补充。

## 输出

- `artifacts/data_audit.json`：形状、坐标、标签、划分、数据范围检查。
- `artifacts/manifest.json`：目标与样本索引，包含数据指纹。
- `artifacts/environment.json`：GPU 正反向与 CUDA NMS 验收。
- `runs/detection/yolo26n_baseline/weights/best.pt`：检测权重。
- `runs/forecast/{current,mean,transformer}_seed42/best.pt`：三个预测头。
- `runs/baseline_report/README.md`：真实运行结果与限制。

特征缓存有配置和数据指纹检查。改变视觉骨干、裁剪配置或输入后需要生成新缓存；不能复用旧缓存冒充新配置的结果。

## 初期验收范围

本轮验收目标是完整跑通数据、GPU 训练、保存恢复、检测与预测联调、定位误差敏感性评价。少量事件上的单种子指标不代表最终研究效果。全部现有图像均包含标注目标，不能据此宣称已验证无目标场景误报能力。

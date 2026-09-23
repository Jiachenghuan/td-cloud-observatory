# 云迹：热带低压检测、勾画与发展预测

此仓库保存截至真值重建之前的研究代码、选定权重、冻结的逐图预测与评价结果。主线是在红外序列上输出最多 5 个候选框，用 SAM 3.1 勾画区域，再用 DINOv3 判断候选目标未来 24 小时是否发展。请先阅读[工程方案](runs/pre_reconstruction/PROJECT_GUIDE.md)和[结果报告](runs/pre_reconstruction/README.md)。[单文件结果页](exports/云迹_完整离线版_v2.html)可以直接打开。

## 仓库内容与体积

- `baseline/`、`scripts/`、`tests/`：项目源代码与检验脚本。
- `runs/`：锁定配置、最优 checkpoint、逐图预测与报告。训练中间轮次和缓存不在仓库内。
- `weights/`：DINOv3 预训练与微调骨干、DINOv2、YOLOE/YOLO26 等选定权重；大文件用 Git LFS。Meta DINOv3 的授权文件随权重保存。
- `artifacts/manifest.json`、标签与一个 2025 年样本：数据结构、分组与运行验收。完整 6 小时序列需单独从原工作区取得，文件校验表见 `data/sequence_sha256.json`。
- 官方 **SAM 3.1 权重不在 GitHub 内**：单文件 3,502,755,717 字节，已超过 3GB 上限。项目成员须分别获得[官方模型访问权限](https://huggingface.co/facebook/sam3.1)，按[固定版本下载与校验](SAM31_SETUP.md)。项目没有提供替代权重来改变已报告的实验。

仓库中的文件和完整的数据、预训练权重分别承担不同作用：仓库可直接复算已冻结预测的指标、运行样本推理；要从头训练并复现全部 2016–2025 年实验，必须取得完整原始数据。不能把单个样本的运行验收当成全量实验复现。

## 1. 克隆与安装

推荐 Windows、NVIDIA RTX 5070 12GB、Python 3.11 和 Git LFS。依次运行：

```powershell
git lfs install
git clone https://github.com/Jiachenghuan/td-cloud-observatory.git cloud-observatory
cd cloud-observatory
git lfs pull
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m scripts.verify_release
```

`requirements-lock.txt` 固定主环境 Python 包版本，并指向官方 CUDA 12.8 wheel 源。其他 GPU 驱动/系统配置应与 PyTorch CUDA 12.8 兼容。Python 3.12 的独立 SAM 环境按 `SAM31_SETUP.md` 安装，只在实际勾画时需要。

## 2. 运行随仓库样本

```powershell
.venv/Scripts/python.exe -m baseline.pipeline_run --recipe runs/pre_reconstruction/locked_pipeline.json --sequence data/Multiple_frames_6h/test/images/NWP2501_WUTIP_0_2025061012_13_15.0_114.2.npy --output reproduction_output/yoloe_sample.json
.venv/Scripts/python.exe -m baseline.pipeline_run --recipe runs/pre_reconstruction/fusion_pipeline.json --sequence data/Multiple_frames_6h/test/images/NWP2501_WUTIP_0_2025061012_13_15.0_114.2.npy --output reproduction_output/fusion_sample.json
```

先运行 `scripts.verify_release` 检查权重哈希。输出路径不可已存在；两条命令都只使用输入的 7 帧像素。加入 `--mode balanced` 可切换到验证集选定的平衡阈值；加入 `--with-sam` 才会调用已另行安装的官方 SAM 3.1。

## 3. 复算冻结评价

仓库中包括验证集与测试集逐图检测、发展评分、锁定阈值和真值清单。无需原始图像即可复算这些既有结果：

```powershell
.venv/Scripts/python.exe -m baseline.audit_fusion_comparison --output reproduction_output/fusion_comparison_audit.json
.venv/Scripts/python.exe -m unittest discover -s tests -p test_teacher_comparison.py
```

主结果：DINO 融合 v1 验证/测试 AP50 为 50.49%/51.37%，Top-5 召回为 87.50%/82.26%；YOLOE 为 33.87%/40.10%，74.04%/85.48%。同一微调预测头、验证集锁定的平衡模式下，融合 v1 的完整流程 F1 为 0.4257/0.3849，YOLOE 为 0.3944/0.3373。测试集已被多次查看，不能视为新的盲测。老师的 DINO 表格数据划分和 AP 实现未知，仅可作外部数字参考。

## 4. 完整数据与从头复现

从原项目工作区取得 `data/Multiple_frames_6h/{train,val,test}/images/*.npy`，放到同名目录。文件是 float32 `[T,T−1,…,T−6]`、形状 `(7,640,640)`；标注与分组索引已保存于仓库。复制后验证：

```powershell
.venv/Scripts/python.exe -m scripts.verify_dataset --full
```

校验会按 `data/sequence_sha256.json` 逐个检查文件大小、SHA-256 和序列形状，并核对数据 manifest。验证通过后，可按[逐阶段命令](runs/pre_reconstruction/PLAN.md)从原数据重新训练检测和预测模型；SAM 3.1 按官方权重单独运行。数据原工作区包含约 39GB 的多种派生视图，仅 6 小时序列就约 12.4GB，无法无损纳入 3GB 仓库。若成员没有原工作区的数据访问权，需要项目负责人通过既有资料库单独提供数据；仓库不会声称能从公开链接自动下载这份数据。

## 可追溯性

- `RELEASE_FILES.json` 列出仓库文件及字节数；`scripts.verify_release` 核对所有随仓库发布的关键权重与锁定 recipe。
- 原实验保存的配置中有当时机器的绝对路径。推理入口会按 SHA-256 找到克隆目录内的同一份 DINOv3 骨干，避免路径变化造成误加载。
- 官方 SAM 3.1 checkpoint 固定 SHA-256：`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`；请由每位成员自行在官方页面授权下载。
- 项目尚未进行真值重建；SAM 的非空率不能作为分割准确率。

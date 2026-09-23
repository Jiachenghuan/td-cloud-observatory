# 数据与阶段接口

本文件描述已有工程产物的读取方式。完成状态与实测指标以 [研究报告](README.md) 和 [最终验证](verification.json) 为准。

## 统一推理输入

`baseline.pipeline_run` 接收匿名 `.npy` 文件：浮点数组 `[7,640,640]`，有限数值且归一化到 `[0,1]`。第 0 帧是当前 T，随后是 T−1h 至 T−6h。无需标注、经纬度或特殊文件名。图像尺寸和时间顺序是当前模型契约，不能直接替换为另一分辨率或逆序数据。

原图预测默认配置为 `runs/pre_reconstruction/locked_pipeline.json`；成对原图 A、区域增强 B 分别为 `forecast_regions/pipeline_A.json`、`pipeline_B.json`。默认原图头是微调 Transformer，与受控 A/B 实验的正则化头不同。使用 B 会自动启用真实 SAM 推理。

输出 JSON 的 `predictions` 最多 5 项，每项包含像素框 `box=[x0,y0,x1,y1]`、检测分数与发展评分。`forecast_uses_masks` 区分掩膜是否实际进入发展模型。`annotations_supplied=false`、`truth_reconstruction=false` 明确本轮边界。发展评分以候选确实代表热带低压为前提，不能当成目标存在概率。

覆盖模式保留预先锁定的低阈值候选；`--mode balanced` 使用验证集选择的阈值，可能输出空列表。空输出是一种合法结果，不补框。入口拒绝覆盖已有同名结果。

## 掩膜与历史特征

统一推理的 `<输出名>_sam31/` 保存 `proposals.json`、`masks.npz`、`status.json` 和运行日志。正式批量缓存位于 `artifacts/pre_reconstruction/sam31_v1/{source}/{key}/`，由同目录根部的 `jobs.json` 列明来源、候选顺序、特征记录和签名。

| 内容 | 形状与含义 |
|---|---|
| `masks.npz:masks` | 布尔 `[N,7,640,640]`；时间顺序 T → T−6h，与输入相同；对象顺序与 proposals 相同 |
| `masks.npz:region_features` | 浮点 `[N,7,8]`；时间顺序 T−6h → T，供预测模型使用 |
| 8 维区域描述 | 是否存在、面积比例、归一化 x/y 中心、归一化 x/y 空间标准差、区域内红外均值/标准差 |
| `status.json` | 官方权重 SHA、源代码版本、实际提示、模式、运行时间、显存与批量来源签名 |

没有掩膜的帧使用全零区域描述，通过第一维 presence 区分缺失。零候选输出形状 `[0,7,640,640]` 与 `[0,7,8]`；状态为 `completed_empty_candidates`，不加载 SAM，也不声称做过分割前向。

提示在 T 帧输入，SAM 向已有的过去帧传播，不读取 T 之后图像。少数原始框越过图像边界时，仅把 SAM 提示裁到可见区域，原框和原 DINO 裁剪中心保持不变。

## 训练与评价来源

| 来源 | 用途 | 是否可用于训练 |
|---|---|---|
| `oracle/train` | 原始干净框的受控特征与 SAM 描述 | 是，911 个目标 |
| `oof/train` | 三折事件/观测隔离检测的匹配候选 | 是，641 个匹配候选；不是额外独立目标 |
| `oracle/val`、`yoloe/val` | 模型、校准和阈值选择 | 仅验证 |
| `oracle/test`、`yoloe/test` | 固定目标与完整候选评价、展示 | 否 |

`oracle` 在受控实验中使用真实框，不是可部署的检测结果。实际统一推理和完整流程评价使用检测框。缓存中的目标 ID 与发展标签服务于离线监督或评价，运行入口不读这些字段。

OOF 当前有效检测产物是 `oof/predictions_bounded.json`，对应特征 `artifacts/pre_reconstruction/features_oof_bounded.pt`。早期未显式分块的 `predictions.json` 保留为历史诊断，不能替代正式缓存。早期 `sam31` 与 `smoke_*` 也不参与正式 A/B 训练。

## 重现本阶段

依赖和 SAM 独立环境见 [SAM31_SETUP.md](../../SAM31_SETUP.md)。下列命令从项目根目录执行，基于现有原始 manifest、原始 DINO 缓存和锁定检测权重；已完成训练通常拒绝覆盖，批量 SAM 可恢复。

```powershell
# 三折 OOF：首次训练；已有折模型时使用有界推理重建正式候选
.venv/Scripts/python.exe -m baseline.oof_detection
.venv/Scripts/python.exe -m baseline.oof_detection --bounded-predict-only
.venv/Scripts/python.exe -m baseline.candidate_features --source oof_bounded
.venv/Scripts/python.exe -m baseline.candidate_features --source yoloe

# 固定正式计划，生成真实掩膜，再训练同预算 A/B
.venv/Scripts/python.exe -m baseline.sam31_dataset --prepare
.venv-sam31/Scripts/python.exe -m baseline.sam31_dataset
.venv/Scripts/python.exe -m baseline.forecast_regions

# 像素输入的实际推理；请使用未存在的输出名
.venv/Scripts/python.exe -m baseline.pipeline_run --sequence runs/detection_improvement/input_example.npy --recipe runs/pre_reconstruction/forecast_regions/pipeline_B.json --output runs/pre_reconstruction/inference/reproduced_B.json

# 验证集提示压力诊断；仅比较预测，不生成软真值
.venv-sam31/Scripts/python.exe -m baseline.sam31_sensitivity
.venv/Scripts/python.exe -m baseline.build_research_dashboard
```

## 下一阶段的交接边界

后续真值重建可读取原始标注、候选框、带来源签名的 SAM 布尔掩膜、时序描述和误差分组，并另建版本化输出目录。本轮只保留这些输入；没有定义或导出软真值，没有多提示共识融合，没有修改原始标签。提示扰动实验仅保存诊断数值，不保存聚合后的掩膜。

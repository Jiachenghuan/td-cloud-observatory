# 当前执行接续点

用户最新要求的 HF 登录、SAM 3.1 下载与完整性校验已完成；原始端到端 goal 仍 active，不能标记完成。

## 正在运行

- SAM 正式批量生成：`sam31_dataset.log`，1919 jobs。初次到 292 因 6 个越界 oracle 框停止，已修复为只裁剪 SAM 提示并追加日志恢复。当前 session 55920。已经完成的缓存会验证来源并跳过。
- 后续流程等待器：`scripts/finish_pre_reconstruction.py`，session 77623；每 20 秒检查已提交 status。全部掩膜完成后依次运行成对区域预测、匿名 A/B 实际推理、原始数据/结果验证、README 生成、dashboard 重建。日志 `finish_pipeline.log`。任一子阶段出错立即退出，需要修复并重启等待器；不要默默跳过。
- 显存采样：session 66879，写 `resources/sam31_gpu.json`。
- 本地预览服务器：session 54312，127.0.0.1:8766，目录 `dashboard`。

## 实现及结果

- 官方 checkpoint 已合法下载到 weights/sam3.1/sam3.1_multiplex.pt，官方 SHA 和 size 验证通过。
- SAM adapter 已解决 3 个官方兼容问题：不支持的 CPU state keyword，Windows 缺 FlashAttention，首次未缓存帧的实际掩膜被官方 merge 提前 return 丢弃。修复后 5 候选 × 7 帧非空实测成功，峰值 6.40–6.49 GiB。
- 所有测试集 121 序列的正式 YOLOE 候选掩膜已经完成，其他 oracle/train/OOF 继续。
- 源代码 `baseline/forecast_regions.py` 做同 911 clean + 641 OOF 训练样本的配对 A/B。B 将 SAM 8 维帧描述符与 1536 维 DINOv3 融合。阈值、C、mode、温度皆只用 validation；测试在保存 selected 后评价。保留原微调 Transformer，不事先声称 B 更强。
- `baseline/pre_reconstruction_diagnostics.py` CPU 已运行完成。含历史顺序/重复当前或最早帧、定位中心偏移、几何框尺度、storm bootstrap recall CI。注意反转几乎不变；重复最早帧 AP 更高是测试压力诊断，不能据此改选模型。
- `baseline/pre_reconstruction_verify.py` 待所有掩膜与实际 A/B 推理完成后执行。检查全部原文件 SHA、掩膜/描述符一致、匿名运行与离线缓存数值。
- `baseline/pre_reconstruction_report.py` 会生成正式 README；当前 README 为明确的中间状态。
- 26 项单元测试通过 `tests.log`。

## 展示

源代码 baseline/dashboard/{index.html,style.css,app.js}，生成器 baseline/build_research_dashboard.py。
已设计中文浅色研究页，真实云图大图、逐帧动画、SAM/框/GT 开关、候选概率、漏检和预测错误筛选、覆盖/平衡阈值、FROC、全流程损失、成对实验表、诊断和方法边界。
已浏览器检查 default viewport、历史切换、下一样本、真实框开关、漏检筛选、平衡无候选场景，无 console errors。默认页头核心数值：85.48% 检测召回、0.762 固定目标预测AP、6.49GiB、21事件。
CUA 已选 browser ID 1；dashboardTab ID 4 URL http://127.0.0.1:8766/。恢复后先 cua.rewriteDocumentation()。最后一定重载最终结果，检查成对数据表和 121/121 masks，然后记录实际 browser_review.json；不能从脚本成功推断视觉检查通过。

## 最后仍需做

1. 监控以上进程，恢复任何具体错误。GPU 重任务不要并发。
2. 如果有必要，补充验证集 SAM 提示偏移/尺度的模型输出一致性诊断（绝不能称像素分割准确率）；当前已完成 A 的中心偏移和几何尺度诊断。
3. 审核成对 A/B 的真实数字、泄漏/匹配逻辑、实际加载后的匿名推理与显存；检查 finish_status.json 与 verification.json。
4. 最终浏览器检查页面，修复问题，保存 browser_review.json；更新根 README 指向结果页。
5. 若所有必须步骤实际完成，才 update_goal complete。最终简洁中文链接结果页/报告，给真正的结果与限制。

## 00:50 左右追加进展

- 官方 SAM 批量 session 55920 已通过 write_stdin 确認 live，日志提交约 675/1919；不是停机或待授权。所有 121 测试序列与 98 验证序列已完成，继续 oracle/train/OOF。
- `baseline/mask_diagnostics.py` 已 CPU 实际运行。测试603候选的历史帧非空率93.72%，没有全历史空或超25%图像的异常大区域；相邻预测掩膜IoU均值.564只是模型一致性，不能叫分割准确率。匹配/误检候选非空率接近。已查看 `diagnostics/sam31_audit.jpg`，包含按固定规则选的最大区域、最少非空帧、最差一致性及6场风暴匹配目标，确有历史空帧失败案例。
- 已锁定额外的验证集 SAM 提示敏感性计划：`baseline.sam31_sensitivity --prepare`，18图18事件，左右上下20%框边长及.75/1.25尺度。仅输出诊断统计，绝不合成软标签。**GPU执行尚未开始；在主批量/finish流程都结束后串行运行 `.venv-sam31/Scripts/python.exe -m baseline.sam31_sensitivity`**，不要与自动匿名pipeline抢GPU。
- `pre_reconstruction_verify.audit_oof_artifacts` 已读取三折实际 trainer args和文件列表，独立确认训练/内部验证/留出之间事件与小时均无交集。最终verify将再次包含该证据。
- README 顶部已更新当前统一入口，旧“Top5尚未端到端评价”已改正。SAM31_SETUP.md 已给环境复现、固定revision、SHA等。锁文件改为相对源码路径。下载脚本默认固定HF revision；pipeline增加权重SHA验证。
- 展示增加检测AP50、召回事件置信区间，以及预测模型选择（微调图像头、成对A、成对B）。尚未完成的A/B选项现在禁用，已有浏览器检查无报错；最终B完成后会默认展示真实B评分，并可切回原图，不再让掩膜叠加与实际模型输入混淆。**最后必须实际检查新启用的B模型选择与模式切换。**
- `forecast_regions.py` 新增视觉特征encoder签名一致性断言，防止混用不同DINO骨干。当前完整训练尚待全部mask，不能标成完成。
- `pre_reconstruction_report.py` 已加入真实mask统计与审阅图、OOF实际文件审核、环境文档链接；仍待最后verify后自动生成。

## 后续验收代码补充（主批量仍 live）

- 基于实际事件/重叠小时，21 场测试风暴构成 **19 个观察连通组**。已重新跑 CPU diagnostics，召回95%区间为 .7672–.9338。界面“独立事件”改为“风暴事件”，不把共享观察误说成独立。
- 新增 `baseline/paired_uncertainty.py`：在已锁定 A/B 测试预测上按上述19组配对bootstrap AP/Brier差值。**report生成器会自动调用它**，不需要手动提前运行；头模型仍未训练完成。
- 验收脚本新增当前原始注释对照：1,139目标的原始COCO框、binary分类、CSV事件/时间已实际检查一致；最终verify也将检查manifest自身fingerprint。
- 新增 `baseline/runtime_edge_verify.py`，**final_verify会自动调用**：挑验证集平衡阈值下零输出样本及多目标样本，复制为匿名NPY，用实际A/B运行，再对缓存概率。GPU只在主batch结束和A/B正式head完成后使用。
- SAM CLI的零候选分支现在不加载模型，保存形状正确的空结果，明确 `completed_empty_candidates` / `actual_segmentation_verified=False`；不冒称做过模型前向。已编译检查，真实边界运行等待final_verify。
- report对于空掩膜/低时序一致性的用词改为“待人工核查”，不能在无像素真值时一律当分割错误。


## 01:20 左右追加交接

- 主 SAM session 55920 / PID212612 实际存活，最新提交约 1450/1919，已经进入 OOF。finish session77623等它并自动继续A/B、实际匿名边界、最终验证。不要启动第二份GPU主任务。
- 新增串行后处理 waiter **session64849**，日志 `finish_sensitivity.log`：等 `finish_status.json` 出现，自动用独立SAM环境运行 `baseline.sam31_sensitivity`，再重新生成报告和页面。因此**不必手动重复启动提示敏感性**。预期最后看到 `Sensitivity and final artifacts ready for browser review.`；若上游失败则需处理，上游未完成时本waiter3小时超时。
- `pre_reconstruction_report.py`现自动纳入敏感性实际数字、8组独立流程复核，浏览器QA状态按browser_review.json动态生成（未检查不声称通过）。报告在浏览器QA记录完成后还需再生成一次/重建页面。
- 展示generator+HTML+JS增加验证集SAM提示敏感性表；没有实际结果时隐藏，完成后展示6个变体。此新增表尚待浏览器QA。
- 26项unittest已经再次全部通过，`tests.log`真实通过记录。此项目没有pytest，使用 `.venv/Scripts/python.exe -m unittest discover -s tests -v`，不必安装pytest。
- `independent_baseline_verification.json`是24组已有完整流程独立计数复核，全部通过。最终自动verify会调用 `verify_system_metrics` 对成对A/B另外8组完整流程+12个oracle统计复核。
- root README 最初两段仍有B待完成文案，等实际结束后更新。最终仍需浏览器模型选择、历史帧、阈值、过滤器、SAM开关实际QA并保存browser_review.json；最后goal完成。


## 最终完成（2026-09-23）

全部1919正式SAM任务、A/B训练、实际匿名推理/空输出/多目标边界、数据完整性、独立指标复核、108次验证集提示扰动、报告与浏览器检查均完成。`completion_audit.json`逐项记录八类目标证据，remaining_required_work为空。`verification.json`、`browser_review.json`均passed，`finish_status.json`为completed。26项unittest通过。主作业55920、77623、64849和最后报告43980均已退出0；仅本地HTTP结果服务器保留供用户查看。

关键结果：Top5检测106/124=85.48%，497FP；成对A AP.768641，B AP.771157，差值95%CI[-.0584,.0660]，没有稳定收益，默认微调原图头保持。B验证选择current，历史掩膜只作诊断/展示，报告和UI已明确。正式掩膜20076帧，SAM批量峰值6.49GiB，冷启动完整流程峰值6.59GiB。原数据2162文件及1139目标标注复核不变。无真值重建。

浏览器tab4 http://127.0.0.1:8766/ 已最终reload，所有页面数字与真实产物一致，无console errors，标记deliverable。报告README包含资源、失败案例和复现命令。无需重复运行实验。

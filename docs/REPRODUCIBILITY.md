# 最终论文与最新研究主线的复现

范围为 2026-11-26 最终 IEEE 论文和 `research_sprint_20261125_20h` 研究。训练为 107 个风暴，开发为 20 个风暴，确认集为 38 个风暴、66 次过境；采用 E40 三种子平均。历史实验从原始观测重新生产的完整流程不属于这个发行包的承诺范围。

## 下载、安装和运行

按仓库 [README](../README.md) 克隆并还原 Release。Windows 使用 `git clone -c core.longpaths=true ...`，否则较长的历史证据路径可能使检出失败。

Release 的 52 个分卷共 3,477,569,074 字节；还原程序核对每个分卷、完整 ZIP 和 10,978 个成员的 SHA-256。数据、初始权重、最终模型、教师、全部冻结预测、参考及科学代码均在其中。只下载 Git 源码不足以运行研究。

CPU 验收环境使用 Python 3.12 和仓库的 `requirements-research-cpu-lock.txt`，与论文绘图环境分开。运行：

```powershell
python scripts/restore_research_release.py --use-gh
python scripts/verify_research_release.py --project reproduced_project/Project --output release_checks/first_run
```

第一条需要已登录的 GitHub CLI；公开访问可省略 `--use-gh`。第二条须使用已安装 CPU 依赖的解释器，输出目录必须是新目录。

| 过程 | 入口及保证 |
| --- | --- |
| 所有冻结比较模型 | `build_model_catalog.py --verify`，校验配置、种子和权重 |
| 真实红外输入推理 | `infer_project.py`，默认加载最终 E40 三种子，支持 CPU/CUDA |
| 主结果与机制比较 | `replay_project.py`，从冻结预测和参考独立重算指标、区间与检验 |
| 教师与空间探索 | `replay_project.py --teacher`、`replay_spatial.py` |
| 学生训练 | `reproduce_training.py --stage student --config all` 校验全部配置输入；加 `--run` 实际训练 |
| 五折微波教师 | `reproduce_training.py --stage teacher`；加 `--run` 实际训练 |
| 空间残差教师 | `reproduce_spatial.py --stage teacher`；加 `--run` 实际训练 |

以上研究入口位于还原后的 `Project/research/research_sprint_20261125_20h/`。实际 GPU 训练请使用兼容驱动的 CUDA PyTorch 和包内 `requirements-research.txt`。训练输出写入新目录，不替换冻结结果。J 未触发，因此没有可以复现的 J 学生训练结果。

学生从提供的 B0 初始权重续训；原始卫星观测下载、历史 B0 从零预训练、此前所有 IR 外折模型训练不在本轮入口中。原始数据标识、来源、预处理规范和历史代码随研究包保留。

## 论文、图表与中文报告

最终论文位于 [`research_20261126`](research_20261126/)，合并 PDF 为正文 8 页、补充材料 5 页。LaTeX 文件可编辑，不依赖训练环境。

在 `docs/research_20261126/latex/` 中运行：

```text
tectonic --keep-logs main.tex
tectonic --keep-logs supplement.tex
```

使用独立绘图环境安装 `latex/tools/requirements.txt`，再运行 `latex/tools/rebuild_figures.py` 和 `latex/tools/rebuild_tables.py`。可设置 `PAPER_FIGURE_OUTPUT` 与 `PAPER_TABLE_OUTPUT` 将结果保存到新目录。七张图从随包证据重建，一张教师诊断图沿用有来源记录的冻结图像；五张表均可重建。详见 [LaTeX 编译与重建说明](research_20261126/latex/README.txt)。

中文报告现在也有独立生成入口，仅使用 Python 标准库、随包统计、径向曲线和 SVG，不再依赖上一写作版目录：

```text
python docs/research_20261126/report_tools/build_report.py --output new_report.html
```

新报告保留交付报告中的相对链接：PDF 和 LaTeX ZIP 应与 HTML 同目录；“完整研究项目”链接指向还原工作区中的原研究归档。在 GitHub 下载环境中，完整研究包应通过本仓库 Release 及还原脚本获取。

## 独立验收与数值边界

2026-11-27 从 GitHub 重新克隆源码，用全新 Python 3.12 CPU 环境还原并验收；运行时阻止读取原工作区中的研究数据。八项检查全部通过，CPU 样例与保存的 FP32 结果最大绝对误差为 0。重新编译的 13 页论文文字和渲染像素均与交付版一致；八张 PNG、五张表和重新生成的中文报告一致。验收收据见 [`../release/research-2026-11-26/audit-20261127/`](../release/research-2026-11-26/audit-20261127/)。

本次检查没有重跑完整训练矩阵。原交付确实重跑过一组学生完整 40 epochs，但未达到逐位一致；其差异已经量化，不能据此声称科学等价或全部配置训练等价。教师原交付重跑的九个伪标签数组逐位一致。详细原始收据保留于研究包。

论文中的早期检测数字也可单独从冻结预测复算：安装 `requirements-metrics.txt` 后运行 `python -m baseline.audit_fusion_comparison --output reproduction_output/metrics.json`。检查对计数和结构要求完全一致，对浮点指标仅允许 `1e-12` 的绝对舍入误差，兼容 Python 3.11/3.12 的求和差异；不需要导入检测模型或 CUDA。

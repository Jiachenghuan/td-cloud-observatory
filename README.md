# 从候选定位到降水组织：可复现研究项目

本次研究检验训练期微波教师与扩展监督，能否改善部署期仅使用红外与几何信息的降水类型组成估计。训练集为 107 个风暴，开发集为 20 个已暴露风暴，独立确认集为 38 个风暴、66 次过境。最终采用 E / epoch 40 / 三种子等权概率平均。

## 阅读与汇报

- [在线项目主页（无需登录）](https://jiachenghuan.github.io/td-cloud-observatory/)
- [正式提交报告：正文与补充材料合并 PDF（在线阅读，13 页）](https://jiachenghuan.github.io/td-cloud-observatory/IEEE_Research_Paper_Combined.pdf)
- [正文与补充材料合并 PDF（13 页）](docs/research_20261126/IEEE_Research_Paper_Combined.pdf)
- [中文交互报告](https://jiachenghuan.github.io/td-cloud-observatory/)（直接在浏览器打开）
- [方法与结果图](docs/research_20261126/latex/figures) / [数值表格](docs/research_20261126/latex/tables)
- [完整研究使用说明](research/research_sprint_20261125_20h/PROJECT_GUIDE.txt)
- [冻结统计](research/research_sprint_20261125_20h/design/FINAL_STATISTICS.json)
- [采用模型清单](research/research_sprint_20261125_20h/execution/ADOPTED_MODEL_MANIFEST.json)

项目主页通过 GitHub Pages 的 `gh-pages` 分支发布，公开内容仅包含 HTML、正文、补充材料及合并 PDF。页面源码保存在 `site/`，可用 `python scripts/build_project_site.py` 从冻结中文报告重新生成；公开网页不包含 LaTeX 下载入口。研究仓库的访问权限与公开网页分开管理。

## 获取完整复现内容

Git 仓库保留可审阅的源码、配置、统计和论文。数据、教师与学生权重、全部冻结预测及参考随对应 Release 发布。52 个分卷（每块最多 64 MiB）总计 3,477,569,074 字节，还原后原研究包约 5.26 GiB；另需空间存放下载缓存与 Python 环境。

使用 Python **3.12**。当前研究的下载与还原仅依赖 Python 标准库。旧版检测项目使用 Git LFS；只复现当前研究时，可跳过旧权重自动下载：

```powershell
# PowerShell；Linux/macOS 可用 GIT_LFS_SKIP_SMUDGE=1 git clone ...
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone -c core.longpaths=true https://github.com/Jiachenghuan/td-cloud-observatory.git
cd td-cloud-observatory
Remove-Item Env:GIT_LFS_SKIP_SMUDGE

# 下载 Release 分卷、逐项校验并还原到新目录
python scripts/restore_research_release.py
```

仓库若为私有，需要被授予仓库访问权限；先执行 `gh auth login`，再使用 `python scripts/restore_research_release.py --use-gh`。也可以手动下载 [research-2026-11-26 Release](https://github.com/Jiachenghuan/td-cloud-observatory/releases/tag/research-2026-11-26) 的全部 52 个分卷，使用 `--assets-dir 分卷所在目录` 离线还原。分卷无需自行改名或解压。

还原入口校验每个分卷、完整 ZIP、清单及 **10,978 个归档成员**的 SHA-256，拒绝覆盖已有目标目录。最新论文同时复制到还原项目的 `output/ieee_revision_20261126_v2/`。研究包中保留的原论文稿和新写作版具有独立版本身份。

## 安装与验证

以下命令在仓库根目录运行。Windows 用 `py -3.12` 创建环境；Linux/macOS 用 `python3.12`，并相应使用 `.venv-research/bin/python`。

```powershell
py -3.12 -m venv .venv-research
& .venv-research/Scripts/python.exe -m pip install --upgrade pip
& .venv-research/Scripts/python.exe -m pip install -r requirements-research-cpu-lock.txt

& .venv-research/Scripts/python.exe -B scripts/verify_research_release.py --project reproduced_project/Project --output release_checks/first_run
```

验证包含：全部冻结模型清单、确认集统计、教师统计、空间探索统计、学生/教师/空间教师训练依赖，以及真实样例 CPU 推理。输出写入新目录，每项日志和最终 `VERIFICATION.json` 均保留。参考数值环境为 Python 3.12.14、NumPy 1.26.4、PyTorch 2.10.0；原 GPU 实验为 CUDA 12.8。跨设备浮点结果可能有差异，CPU 样例校验使用绝对容差 2e-6。

上述锁定文件安装 CPU 版 PyTorch，适合换机验收。实际 GPU 训练请另建环境，按还原包的 `requirements-research.txt` 与本机驱动安装 CUDA 版 PyTorch。Windows 克隆命令启用仓库级长路径支持，不修改系统或全局 Git 设置。

完整复现范围、论文重建命令与本次独立验收见 [复现指南](docs/REPRODUCIBILITY.md)。

## 实际推理与重新训练

进入 `reproduced_project/Project` 后，用安装好依赖的 Python 执行：

```text
python research/research_sprint_20261125_20h/infer_project.py --input research/research_sprint_20261125_20h/sample/sample_ir_input.npz --output reproductions/my_demo/prediction.npz --device cpu
python research/research_sprint_20261125_20h/replay_project.py
python research/research_sprint_20261125_20h/reproduce_training.py --stage student --config E --seed 2026111201
python research/research_sprint_20261125_20h/reproduce_training.py --stage teacher
```

训练入口默认核验数据并打印计划；加 `--run` 启动实际训练。学生续训从随包提供的 B0 权重开始，教师从随包输入特征开始。实际 GPU 训练按本机驱动安装合适的 PyTorch 构建。所有训练输出进入新的 `reproductions` 目录，原实验文件不被覆盖。输入须符合 [22 通道规范](research/research_sprint_20261125_20h/FEATURE_CONTRACT.json)。

本轮曾真实重跑一个学生配置的完整 40 epochs，并量化了与原模型的差异；教师重跑的九个伪标签数组逐位一致。详情见 [研究使用说明](research/research_sprint_20261125_20h/PROJECT_GUIDE.txt) 与随包复现收据。此次发行验证重新运行复算和推理，不重新训练整个实验矩阵。

## 范围与来源

本次 Release 覆盖当前论文的冻结训练输入、初始与最终权重、教师、对照、确认预测、参考、统计和代码，可独立执行上述流程。原始卫星观测的全部缓存、历史上游预训练和所有早期研究工作区不在本次重建范围；来源清单、处理代码与边界随包保留。当前还原流程不依赖作者电脑的 F 盘目录联接。

早期检测、勾画与发展预测阶段继续保留，阅读 [早期版本说明](README_BASELINE.md)。其完整课程数据和授权 SAM 权重仍按原说明单独获取，不将它们表述为当前 Release 已包含的数据。

第三方模型、代码、数据各自沿用来源许可与使用条件，详见 [第三方来源](research/research_sprint_20261125_20h/THIRD_PARTY_SOURCES.txt) 和 [历史第三方说明](THIRD_PARTY_NOTICES.md)。

## 网络不稳定时发布或恢复上传

维护者使用 `scripts/publish_research_release.ps1 -AssetsDirectory 分卷目录` 发布。脚本仅在当前调用中沿用 Windows 已启用的系统代理，退出后恢复原环境变量；也可用 `-Proxy http://127.0.0.1:7897` 指定已运行的代理。

上传串行进行，每块最多 64 MiB，每块最多重试 6 次。每次重试先读取服务端状态：已上传且 SHA-256 相同的块直接复用；仅清理当前草稿发行中对应名称的未完成占位对象；已完成但哈希不同的对象保留并报错。中断后重新运行相同命令即可从尚未完成的块继续。进度追加记录在分卷目录的 `UPLOAD_PROGRESS.log`。这是按块恢复，失败块会重新传输。

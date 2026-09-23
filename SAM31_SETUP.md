# SAM 3.1 环境与权重复现

当前工作区已经安装并完成实际运行。SAM 使用独立 `.venv-sam31`，原检测与 DINO 继续使用 `.venv`；两个环境不会同时加载 GPU 大模型。SAM 冻结作推理，预测头用原发展标签训练。本项目没有声称能在 12GB 上全参数训练 SAM 3.1。

## 固定来源

- 源码：https://github.com/facebookresearch/sam3 ，commit `2345a4ad109ac29c569da749c91d84f10dc08c40`。
- 官方模型：https://huggingface.co/facebook/sam3.1 ，revision `daa63191845a41281374e725f4c9e51c7a824460`。
- 文件：`sam3.1_multiplex.pt`，3,502,755,717 字节。
- SHA-256：`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`。
- Python 3.12.14、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128；完整环境见 `requirements-sam31-lock.txt`。该锁文件使用工作区相对源码路径，不依赖某个用户名。

## 新工作区的安装顺序

在项目根目录使用 PowerShell。需要可调用的 Git 和 Python 3.12；原实验使用 3.12.14。若源码目录已存在，先检查 `git -C .tools/sam3 rev-parse HEAD`，不要覆盖用户改动。

```powershell
git clone https://github.com/facebookresearch/sam3.git .tools/sam3
git -C .tools/sam3 checkout 2345a4ad109ac29c569da749c91d84f10dc08c40
py -3.12 -m venv .venv-sam31
.venv-sam31/Scripts/python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.venv-sam31/Scripts/python.exe -m pip install -r requirements-sam31-lock.txt
```

最后一步复用上一行已安装的 CUDA wheel。权重需要获得官方访问许可，再通过官方设备授权登录；不要把密码或令牌复制到项目、日志或聊天中。

```powershell
.venv-sam31/Scripts/hf.exe auth login
.venv-sam31/Scripts/python.exe scripts/download_sam31.py
```

下载脚本默认固定上述 revision，验证官方 LFS SHA-256 与文件大小，写入 `weights/sam3.1/provenance.json`。

## 本项目适配

`baseline/sam31_adapter.py` 保留官方权重与架构，显式处理当前源码的参数兼容、Windows attention 后端与首次帧结果缓存问题。每次实际推理会记录这些适配、源码 commit、权重 SHA、提示方式、时延与显存。

官方实例提示的标签 2/3 表示边框两角。T 帧候选提示后，向历史 6 帧传播，最终保存顺序仍为 T、T−1h、…、T−6h；区域特征转为最早到当前，与 DINO 时序一致。超过图像边缘的训练 oracle 框只在传给 SAM 时裁到可见图像，原标注与 DINO 裁剪保持不变。

可复現推理和结果入口见 [当前研究报告](runs/pre_reconstruction/README.md)。

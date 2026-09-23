# 第三方模型与代码来源

此项目的研究代码及权重依赖以下第三方项目。使用、共享和继续训练时，请阅读各自官方页面的完整条款：

- DINOv3 预训练骨干以及基于它微调的骨干：[Meta DINOv3 模型页](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)；随仓库附有原始 `weights/dinov3-vitb16-pretrain-lvd1689m/LICENSE.md`。
- SAM 3.1：[官方 gated checkpoint](https://huggingface.co/facebook/sam3.1) 与[源码](https://github.com/facebookresearch/sam3)。权重不在此仓库；每位成员须在官方页面取得访问权限。
- YOLOE / YOLO26：[Ultralytics 官方项目](https://github.com/ultralytics/ultralytics)。使用的包版本记录在 `requirements-lock.txt`。
- DINOv2：[官方模型项目](https://github.com/facebookresearch/dinov2)。

仓库中的训练衍生权重保留原项目、原权重和本实验配置的可追溯信息。第三方材料的条款以原发布方为准。

# 第三方来源与使用边界

## 数据

1. **ModaNet / eBay**：https://github.com/eBay/modanet  
   使用官方 `modanet2018_instances_train.json` 中的图片条目、13 类类别和实例多边形。标注许可为 CC BY-NC 4.0，限非商业研究用途。官方 val JSON 的 `annotations` 为空，因此本项目不把官方 val 伪装成本地真值测试集，而是在官方 train 中建立独立的自定义固定子集。

2. **PaperDoll / Chictopia 原图**：ModaNet 标注依附于 PaperDoll 图片。原图权利不随 ModaNet 标注许可证转移。公开仓库默认不提交原图大包。

3. **原图镜像**：https://github.com/cad0p/maskrcnn-modanet/releases/download/v0.9/images.zip  
   仅作为 PaperDoll 原图获取入口。镜像项目的代码许可不等于其中图片的许可。程序通过文件名、尺寸、可解码性和 SHA-256 校验实际样本。

## 代码与模型

- PyTorch 官方 Mask R-CNN 微调教程：https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html  
  参考目标格式、检测框/掩码输出头替换和 COCO 评价方式；本工程的数据校验、固定划分、训练记录、辅助指标、独立掩码导出和可视化由本项目重新组织实现。
- Torchvision Mask R-CNN / COCO 预训练权重：https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html
- FilippoBotti/Mask_RCNN：https://github.com/FilippoBotti/Mask_RCNN （MIT）  
  仅用于交叉了解 ModaNet 的 COCO 读取流程；没有复制其固定拉伸图像、目录排序映射或额外配饰分类分支。
- Mask R-CNN 论文：https://arxiv.org/abs/1703.06870
- ModaNet 论文：https://arxiv.org/abs/1807.01394

## 独立性声明

本项目不复制同课程其他同学的代码、数据包、预测结果、实验数值、网页、PPT 或论文文字。固定划分、混淆矩阵/PR 思路、最佳最差案例、耗时记录和第三方声明属于通用实验规范；具体模型、数据、训练过程、输出和数值均由本工程独立产生。

公开仓库前仍需由项目作者确认本代码的许可证，并保留数据与模型的原始许可说明。

# 基于 Mask R-CNN 的时尚服装实例分割

本项目研究如何将通用实例分割模型迁移到细粒度服装场景。方法以 COCO 预训练的 Mask R-CNN 为基础，在 ModaNet 人工实例标注上比较冻结策略、训练周期与数据增强，并通过独立测试、消融、多随机种子和错误分析评价模型。代表模型在 200 张独立测试图上取得 0.450147 的 mask AP。

## 1. 研究内容与技术路线

### 1.1 研究任务与模型结构

输入为时尚人物图片，输出包括每件服装或配饰的类别、检测框、置信度和实例掩码。模型采用 Torchvision 的 **Mask R-CNN ResNet-50-FPN**：

1. ResNet-50 与特征金字塔网络提取多尺度特征；
2. 区域候选网络生成候选区域；
3. 检测头完成类别与边界框预测，掩码头生成实例级分割结果。

选择 Mask R-CNN 是因为它的检测分支和实例掩码分支共享 ResNet-50-FPN 特征，且 Torchvision 提供了 COCO 预训练权重，适合在 1,400 张小规模服装数据上开展迁移实验。

模型使用 COCO 预训练权重初始化，随后替换检测分类与回归头、实例掩码头。类别数为 **14，即 13 个前景类别加 1 个背景类**，不直接沿用 COCO 的 91 类输出。

### 1.2 迁移与冻结策略

| 策略 | 可训练部分 | 用途 |
|---|---|---|
| heads | 冻结整个 backbone，训练后续区域候选与预测头 | 检查仅适配任务输出头的效果 |
| partial | 冻结 ResNet 的 conv1、bn1、layer1、layer2，开放高层语义与其余模块 | 在保留底层通用特征的同时适配服装语义 |

两种策略先进行相同 8 轮条件下的对比，后续消融与长周期实验采用 partial。代码也保留 full 配置接口，但本文结果不将其作为独立实验组报告。

### 1.3 技术路线

项目按照以下路线开展：

**固定数据子集与标注检查 → COCO 预训练模型初始化 → heads/partial 微调策略对比 → 训练周期与数据增强实验 → 验证集选模 → 独立测试评价 → 消融、多种子与错误分析 → GUI 辅助展示。**

验证和测试采用短边 512、长边上限 768 的输入变换。训练阶段默认以 0.5 概率水平翻转；组合增强进一步包括：

- 从 480、512、576 中随机选择训练短边尺度；
- 以 0.8 概率进行亮度、对比度和饱和度扰动，各项系数在基准值上下 15% 内随机采样。

每轮训练后在验证集计算 mask AP，保存验证指标最佳的权重。测试集只在模型与实验设置确定后用于独立评价。

## 2. 数据集与标注

数据来自 ModaNet 官方训练标注及对应 PaperDoll 图片。课程实验使用固定子集，并检查图片尺寸、解码有效性、重复内容和划分泄漏。

| 项目 | 数量 |
|---|---:|
| 总图片数 | 1,400 |
| 总实例数 | 7,159 |
| 类别数 | 13 |
| 训练集 | 1,000 张 / 5,109 实例 |
| 验证集 | 200 张 / 1,034 实例 |
| 测试集 | 200 张 / 1,016 实例 |

三个本地划分均来自具有真值的官方 train 标注。标注以官方多边形为主，加载时解码为逐实例二值掩码；针对部分历史检测框噪声，训练目标中的边界框由掩码重新计算。13 个类别为 bag、belt、boots、footwear、outer、dress、sunglasses、pants、top、shorts、skirt、headwear 和 scarf/tie。

## 3. 实验环境与训练配置

### 3.1 实验环境

以下为代表模型正式训练记录所用环境：

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11 |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU |
| Python | 3.11.9 |
| PyTorch | 2.6.0+cu124 |
| Torchvision | 0.21.0+cu124 |
| CUDA Runtime | 12.4 |
| 混合精度 | 开启 AMP |
| DataLoader workers | 2 |

### 3.2 训练配置

| 项目 | 配置 |
|---|---|
| 代表模型训练轮数 | 16 轮，第 13 轮验证集 mask AP 最佳 |
| 微调策略 | partial |
| 优化器 | SGD，momentum = 0.9 |
| 初始学习率 | 0.0025 |
| 权重衰减 | 0.0001 |
| 批大小与梯度累积 | batch size = 1，accumulation steps = 2，等效批量为 2 |
| 长周期学习率策略 | MultiStepLR，在第 10、14 轮节点衰减，gamma = 0.1 |
| 8 轮策略与消融实验 | 默认 StepLR，step size = 2，gamma = 0.1 |
| 随机种子 | 代表实验为 42；多种子复核为 42、43、44 |

8 轮实验用于冻结策略比较和二因素消融，16 轮实验用于长周期控制与多种子复核。不同组别的训练轮数和学习率策略在结果表中分别说明，不将短周期结果直接解释为长周期规律。

## 4. 实验设计与评价指标

### 4.1 实验分组

1. **微调策略对比**：heads 与 partial 均训练 8 轮，比较冻结主干和部分解冻的差异。
2. **二因素消融**：在相同 8 轮设置下分别启用多尺度、颜色增强及二者组合。
3. **长周期控制**：比较共同 8 轮基线、16 轮无增强与 16 轮组合增强。
4. **多随机种子复核**：两种 16 轮方案分别使用种子 42、43、44。
5. **错误分析**：统计背景误检、重叠不足、分类混淆、重复检测及不同尺寸实例的表现。

### 4.2 评价指标

- **COCO 实例指标**：bbox AP、mask AP、AP50 和 AP75 为主要评价依据。
- **辅助语义指标**：将实例掩码投影为语义结果后计算 mIoU 与 Dice，不能替代实例级 mask AP。
- **边界质量**：使用边界 F1 观察分割轮廓的贴合程度。
- **固定阈值诊断**：在置信度 0.50、掩码 IoU 0.50 下统计匹配与错误类型；这些统计不是 COCO AP 的数学分解。
- **定性分析**：保存最佳、最差和域外预测案例。无人工真值的域外图片不参与 AP 计算。

## 5. 实验结果与分析

### 5.1 独立测试集结果

代表模型采用部分解冻和组合增强，训练计划为 16 轮，最佳权重来自第 13 轮验证集。下表结果均在未参与训练和选模的 200 张测试图上计算。

| 指标 | 测试结果 |
|---|---:|
| bbox AP | 0.481131 |
| mask AP | 0.450147 |
| mask AP50 | 0.678828 |
| mask AP75 | 0.518794 |
| 辅助语义 mIoU | 0.539029 |
| 辅助语义 Dice | 0.688376 |
| 边界 F1 | 0.530211 |

测试集代表案例：

![测试集预测案例](README_assets/prediction_example.png)

### 5.2 微调策略与训练曲线

相同 8 轮设置下，heads 的测试 mask AP 为 0.257893，partial 为 0.416017。该结果说明，在当前小样本服装任务中，只训练输出头不足以充分适配服装类别与掩码，开放高层主干特征更有效。

![训练与验证曲线](README_assets/training_curves.png)

图中同时给出 heads、partial 与后续 16 轮组合增强模型的训练记录。代表模型的提升来自部分解冻、训练周期、学习率调度和数据增强等设置的共同变化，不能全部归因于单一因素。

### 5.3 消融与长周期控制

| 实验设置 | 训练轮数 | mask AP |
|---|---:|---:|
| 无多尺度、无颜色增强 | 8 | 0.417135 |
| 仅多尺度 | 8 | 0.410482 |
| 仅颜色增强 | 8 | 0.417660 |
| 多尺度＋颜色增强 | 8 | 0.410510 |
| 无增强 | 16 | 0.435523 |
| 组合增强 | 16 | 0.450147 |

8 轮短周期内，多尺度与颜色增强没有表现出独立收益；延长训练并配合后期学习率衰减后，组合增强方案进一步提高了测试指标。该结果只描述当前课程设置，不外推为所有数据规模下的普遍结论。

完整数据见 `results/ablation_summary.csv`、`results/factorial_effects.csv` 和 `results/long_control_comparison.csv`。

### 5.4 逐类结果

| 类别 | mask AP | mask AP50 |
|---|---:|---:|
| bag | 0.429002 | 0.756967 |
| belt | 0.216544 | 0.525008 |
| boots | 0.247032 | 0.370901 |
| footwear | 0.261472 | 0.520408 |
| outer | 0.372195 | 0.649616 |
| dress | 0.524494 | 0.738847 |
| sunglasses | 0.535502 | 0.870393 |
| pants | 0.644409 | 0.854894 |
| top | 0.457966 | 0.671911 |
| shorts | 0.670100 | 0.866518 |
| skirt | 0.638112 | 0.750196 |
| headwear | 0.622476 | 0.901686 |
| scarf/tie | 0.232607 | 0.347420 |

shorts、pants 和 skirt 的 mask AP 相对较高；belt、scarf/tie 和 boots 较低。逐类差异需要结合类别样本量、目标尺寸和类别混淆理解，总体 AP 提升不代表每个类别都同步提升。完整逐类结果见 `results/metrics/v21_augmented_test_metrics.json` 和 `results/v21_per_class_mask_ap.png`。

### 5.5 多随机种子复核

| 方案 | 三个种子的 mask AP | 均值 ± 样本标准差 |
|---|---|---:|
| 16 轮无增强 | 0.435523 / 0.439241 / 0.436872 | 0.437212 ± 0.001883 |
| 16 轮组合增强 | 0.450147 / 0.449450 / 0.444689 | 0.448095 ± 0.002971 |

相同种子的三组配对差值分别为 +0.014624、+0.010209、+0.007817，平均为 +0.010883。三次重复属于描述性稳定性检查，不构成统计显著性检验。

![两方案三个随机种子的指标对比](README_assets/multiseed_metrics.png)

### 5.6 错误分析

在置信度 0.50、掩码 IoU 0.50 的固定诊断口径下：

- 1,016 个真值实例中正确匹配 709 个；
- 1,170 个阈值以上预测中，包括 222 个背景误检、126 个重叠不足、70 个分类混淆和 43 个重复检测；
- 小、中、大实例的 mask AP 分别为 0.364301、0.417734、0.442908；
- 主要混淆包括 boots→footwear、top→outer、outer→top 等。

完整逐图与逐实例结果见 `results/error_analysis/`。

## 6. 环境安装与实验复现

> **数据与权重说明：** GitHub 仓库保留源码、数据清单、汇总结果和 README 图片；原始图片、完整标注、模型权重和大体量运行产物随课程提交 ZIP 提供。仅克隆仓库可以阅读代码并运行不依赖数据的单元测试；完整训练、评价和 GUI 推理需要使用课程 ZIP 中的 `data/`、`weights/` 等目录。

### 6.1 安装依赖

推荐 Windows 10/11、Python 3.11 和 NVIDIA CUDA GPU；没有可用 NVIDIA GPU 时也可使用 CPU 推理。

```powershell
pwsh -NoProfile -File .\scripts\setup_env.ps1
```

安装脚本会单独安装固定 CUDA 版本的 PyTorch 2.6.0 和 Torchvision 0.21.0，再安装 `requirements.txt` 中的其余依赖。仅执行 `pip install -r requirements.txt` 不会安装 PyTorch 和 Torchvision。

```powershell
& .\.venv\Scripts\python.exe .\scripts\check_setup.py
& .\.venv\Scripts\python.exe -m unittest discover -s .\tests -v
```

### 6.2 数据校验与训练

```powershell
pwsh -NoProfile -File .\scripts\verify_data.ps1
pwsh -NoProfile -File .\scripts\run_v21.ps1
```

`run_v21.ps1` 执行 16 轮组合增强训练、验证集选模和独立测试。其他实验脚本包括 `run_ablation.ps1`、`run_long_control.ps1` 和 `run_multiseed.ps1`。

### 6.3 独立测试与结果复核

```powershell
pwsh -NoProfile -File .\scripts\evaluate_v21.ps1
pwsh -NoProfile -File .\scripts\run_v22.ps1
```

`run_v22.ps1` 利用完整课程包保留的紧凑运行记录复核错误分析和多种子统计，不要求重新完成全部历史训练。

### 6.4 任意图片命令行预测

```powershell
& .\.venv\Scripts\python.exe .\predict.py `
  --checkpoint .\weights\v21_best.pt `
  --input .\examples\input `
  --output-dir .\outputs\my_prediction `
  --score-threshold 0.5 --device auto
```

## 7. GUI 辅助演示

GUI 仅用于展示单图推理与交互结果，不参与模型训练和测试指标计算。主画布支持分割结果、原始图片和左右对比，可调节置信度与掩码阈值，并保存 PNG 结果图和 JSON 数值记录。

![时尚智能 GUI 运行界面](README_assets/gui_main.png)

完成依赖安装后，Windows 下可双击 `启动GUI.bat`，或执行：

```powershell
& .\.venv\Scripts\python.exe .\gui_app.py
```

GUI 默认读取 `weights/v21_best.pt`，图片仅在本机处理。自行上传图片没有人工真值时，结果只用于定性观察。

## 8. 目录结构

以下为完整课程包的主要结构：

```text
fashion-instance-v2/
├─ README.md                  # 项目研究说明与复现指南
├─ README_assets/             # README 图片资源
├─ requirements.txt           # 除 PyTorch 外的 Python 依赖
├─ train.py                   # 微调、验证集选模与断点续训
├─ evaluate.py                # 独立测试评价
├─ predict.py                 # 任意图片预测与独立掩码导出
├─ gui_app.py                 # 中文可视化界面
├─ 启动GUI.bat
├─ GUI使用说明.md
├─ fashion_v2/                # 数据、模型、评价与可视化模块
├─ scripts/                   # 环境、训练、评价与复核脚本
├─ weights/                   # 代表最佳权重
├─ data/                      # 固定图片、标注、manifest 与审计
├─ examples/                  # 域外输入示例与预测输出
├─ results/                   # 指标、消融、多种子、错误分析和图表
├─ runs/                      # 用于离线复核的紧凑运行记录
├─ tests/                     # 合成小数据单元测试
└─ docs/                      # 开发、验证与第三方来源说明
```

## 9. 完整项目与模型说明

GitHub 仓库主要用于源码版本管理、实验过程展示和结果复核；完整课程包 ZIP 随课程提交，包含可离线运行的数据、权重和详细产物。

| 交付内容 | 获取方式 |
|---|---|
| 源码、README、数据划分清单、汇总指标与图表 | 当前 GitHub 仓库 |
| 完整图片与标注、代表权重、逐图结果、详细运行记录和中文 GUI | 课程提交 ZIP |
| 完整 ZIP 的 SHA-256 校验值 | 随课程提交的 `.sha256.txt` 文件 |

使用课程 ZIP 时无需再单独下载权重或标注。GitHub 仓库便于在线阅读和版本管理，课程 ZIP 用于离线复现、GUI 演示和课程提交。

代表模型采用组合增强方案训练，最佳权重来自第 13 轮验证集，保存在 `weights/v21_best.pt`。该文件名是内部实验标识。

## 10. 结果解释与限制

1. 本项目使用课程规模自定义子集，不是 ModaNet 官方排行榜成绩。
2. 小样本和类别不均衡会导致部分类别波动，总体 AP 提升不代表每个类别都提升。
3. 域外图片仅用于定性展示，不据此宣称准确率。
4. 辅助语义指标由实例掩码投影得到，不能替代实例级 mask AP。
5. 原图与标注的许可不同，公开分发和商用边界见 `docs/THIRD_PARTY.md`。

## 11. 第三方来源

- ModaNet 数据集与标注说明：https://github.com/eBay/modanet
- Mask R-CNN：https://arxiv.org/abs/1703.06870
- Torchvision 模型说明：https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html
- 原图镜像与完整来源、许可边界见 `docs/THIRD_PARTY.md`。

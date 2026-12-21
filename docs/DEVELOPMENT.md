# Fashion Instance V2：服装检测与实例分割微调实验

这是《时尚智能：理论、技术及应用》课程项目的 V2 工程。目标是输入一张时尚图片，输出服装类别、实例检测框、置信度和每件实例独立的掩码，并用真实留出数据报告检测与分割精度。

与旧版“5 张图片 + COCO 预训练模型直接推理”不同，V2 包含真实实例标注、固定数据划分、Mask R-CNN 微调、验证集选模、测试集定量评价和失败案例分析。旧工程不覆盖。

> 当前仓库不预写任何训练精度。只有实际运行后生成的 `metrics.json`、权重和图表才是实验结果；`runs/smoke` 仅用于软件检查，不能写进论文当正式指标。

## 1. 能回答的关键问题

- **数据从哪里来**：eBay ModaNet 官方训练标注，原图来自其对应的 PaperDoll 图片，通过可访问的公开镜像恢复。
- **有没有人工标签**：有。使用数据集发布方已有的 13 类实例多边形人工标注；本项目没有伪称重新人工标注，也不把模型输出当人工真值。
- **有多少数据**：官方训练 JSON 含 52,377 个图片条目、265,705 条实例标注。本机已生成并审计固定子集：1,000/200/200 张训练/验证/测试图片，共 1,400 张、7,159 个实例；实际 ID 与哈希以 `data/processed/manifest.json` 为准。
- **是否训练**：是。以 COCO 预训练 Mask R-CNN 为初始化，替换 13 类检测头和掩码头，分别进行冻结主干与部分解冻微调。
- **评价指标**：主指标为 COCO bbox AP、mask AP、AP50、AP75；辅助指标为固定阈值下的语义投影 mIoU、Dice、边界 F1 和单图耗时。AP 与辅助语义指标不能混为同一种评价。
- **能否复现**：固定随机种子、图片 ID 和哈希，保存运行环境、逐轮日志、最佳权重、逐图指标、最佳/最差案例及第三方声明。

## 2. 工程结构

```text
fashion-instance-v2/
├─ prepare_from_archive.py   # 推荐：从本地原图 ZIP 校验并固定划分
├─ prepare_data.py           # 备选：从 PaperDoll 原始 URL 恢复（大量旧链接已失效）
├─ train.py                  # 微调、验证集选模、日志与权重
├─ evaluate.py               # COCO AP、辅助掩码指标与耗时
├─ predict.py                # 单图/文件夹预测，导出独立 PNG 掩码
├─ visualize_results.py      # GT/预测对照、最佳/最差案例
├─ visualize_ground_truth.py # 真实标注叠加抽查
├─ summarize_dataset.py      # 泄漏、尺寸、哈希和类别支持检查
├─ plot_history.py           # 真实训练曲线
├─ compare_experiments.py    # 两种微调策略与分类别 AP 对比
├─ fashion_v2/               # 数据、模型、训练、评价与可视化模块
├─ scripts/                  # Windows 一键环境、数据和实验脚本
├─ tests/                    # 合成小数据单元测试（不属于正式实验）
└─ THIRD_PARTY.md            # 数据、代码、模型和许可边界
```

## 3. 环境配置

推荐 Windows + Python 3.11 + NVIDIA 显存 6GB 及以上。脚本在项目内创建 `.venv`，安装 PyTorch 2.6.0 / Torchvision 0.21.0 的 CUDA 12.4 版本；不会依赖旧版 Python 3.8 的 CPU 版 PyTorch。

```powershell
cd C:\Users\29842\Desktop\fashion-instance-v2
.\scripts\setup_env.ps1
.\.venv\Scripts\python.exe .\scripts\check_setup.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

若机器没有可用 CUDA，可把后续命令的 `--device auto` 改为 `--device cpu` 做流程检查，但完整训练会明显变慢。

## 4. 数据准备

### 4.1 推荐：官方标注 + 可访问原图镜像

默认把约 1.96GB 的原图 ZIP 放在 D 盘，只把课程子集提取到项目中：

```powershell
.\scripts\prepare_dataset.ps1 -DataRoot 'D:\fashion-instance-data\modanet' `
  -Train 1000 -Val 200 -Test 200 -Seed 42
```

也可以手动执行：

```powershell
$py = '.\.venv\Scripts\python.exe'
$ann = '.\data\raw\modanet\modanet2018_instances_train.json'
& $py .\prepare_from_archive.py `
  --annotations $ann `
  --image-archive 'D:\fashion-instance-data\modanet\images.zip' `
  --output-dir '.\data\processed' --train 1000 --val 200 --test 200 --seed 42

& $py .\summarize_dataset.py `
  --images '.\data\processed\images' --annotations $ann `
  --manifest '.\data\processed\manifest.json' `
  --output-dir '.\data\processed\audit' --verify-hashes
```

程序只在图片存在、可解码、尺寸与标注一致且内容不重复时接纳样本。`manifest.json` 保存每个 split 的实际图片 ID、文件名、尺寸和 SHA-256；`audit/category_support.csv` 报告各类别在各 split 中的图片数和实例数。

**不要混用官方 val JSON 做本地评价**：该文件只有图片条目，没有 annotations。V2 的三个 split 都是从官方 train 标注中有真值的图片建立的自定义固定子集，论文中必须明确这一点，不能声称是官方测试集成绩。

### 4.2 小规模流程数据

需要快速检查时，可使用不同输出目录，避免覆盖正式数据：

```powershell
& $py .\prepare_from_archive.py --annotations $ann `
  --image-archive 'D:\fashion-instance-data\modanet\images.zip' `
  --output-dir '.\data\smoke' --train 24 --val 4 --test 4 --seed 42
```

## 5. 训练与验证

### 5.1 先做软件冒烟检查

在正式数据准备完成后：

```powershell
.\scripts\smoke_test.ps1
```

它只用 2 张训练图、2 张验证图和 2 张测试图检查前向、反向、保存与评价链路。该指标没有课程实验意义。

### 5.2 两种正式微调策略

- `heads`：冻结整个 backbone，训练 RPN、检测头和掩码头。
- `partial`：冻结 ResNet 的浅层（conv1、layer1、layer2），训练 layer3、layer4、FPN、RPN 和输出头。

两组实验使用相同图片、随机种子、输入尺寸、学习率、批大小和轮数，只改变解冻策略。验证集 mask AP 用于选择 `best.pt`，测试集不参与逐轮选模。

```powershell
.\scripts\run_experiments.ps1 -Epochs 8
```

也可单独运行：

```powershell
& $py .\train.py `
  --images '.\data\processed\images' --annotations $ann `
  --manifest '.\data\processed\manifest.json' `
  --output-dir '.\runs\partial' --epochs 8 `
  --batch-size 1 --accumulation-steps 2 --workers 2 `
  --lr 0.0025 --freeze partial --min-size 512 --max-size 768 `
  --seed 42 --device auto
```

RTX 3050 Laptop 6GB 默认从 batch size 1 开始，CUDA 下自动启用混合精度。若显存不足：保持 batch size 1，把 `--min-size 384 --max-size 640`、`--workers 0`，并增大 `--accumulation-steps 4`；不要把“梯度累积步数”误写成真实 batch size。

主要输出：

- `last.pt`：最后一轮，可用于断点续训；
- `best.pt`：验证集 mask AP 最优权重；
- `history.jsonl`：逐轮损失、验证指标和耗时；
- `environment.json`：Python、Torch、GPU、参数数量和实际数据量；
- `validation/epoch_XX/metrics.json`：对应轮次的真实验证指标。

## 6. 测试集评价与图表

```powershell
& $py .\evaluate.py `
  --checkpoint '.\runs\partial\best.pt' `
  --images '.\data\processed\images' --annotations $ann `
  --manifest '.\data\processed\manifest.json' `
  --split test --output-dir '.\runs\partial\test'

& $py .\visualize_results.py `
  --checkpoint '.\runs\partial\best.pt' `
  --images '.\data\processed\images' --annotations $ann `
  --manifest '.\data\processed\manifest.json' --split test `
  --per-image-csv '.\runs\partial\test\per_image_metrics.csv' `
  --selection worst --top-k 6 --output-dir '.\runs\partial\test\worst_cases'
```

`evaluate.py` 输出：

- `metrics.json`：bbox/mask AP、分类别 AP、辅助 mIoU/Dice/边界 F1、耗时；
- `per_image_metrics.csv`：逐图指标，可定位最佳和最差样本；
- `predictions_coco.json`：实例检测与 RLE 掩码预测；
- `ground_truth.json`：实际参与评价的固定真值；
- `coco_summary.txt`：pycocotools 原始汇总文本。

辅助语义指标先将同一类别的实例投影为语义区域，再计算 IoU 和 Dice；它不能替代实例级 mask AP。边界 F1 默认容差 2 个原图像素，阈值和容差都会写入元数据。自动失败标签只是筛查提示，最终失败归因需人工看图。

## 7. 任意图片预测

```powershell
& $py .\predict.py `
  --checkpoint '.\runs\partial\best.pt' `
  --input '.\examples' --output-dir '.\predictions\pexels' `
  --score-threshold 0.5 --mask-threshold 0.5
```

每个实例输出：类别 ID/名称、XYXY 检测框、置信度、掩码面积、RLE、独立 PNG 掩码路径。`predictions.json` 记录全部数值，`*_prediction.png` 仅用于直观检查。域外图片不参与测试集指标。

### 7.1 V2.2 本地 GUI

双击 `启动GUI.bat`，或运行 `.\.venv\Scripts\python.exe .\gui_app.py`。界面支持选择任意图片、后台加载模型、原图/结果并排显示、实例数值表、置信度与掩码阈值实时调节，以及 PNG/JSON 结果保存。GUI 默认读取上交版 `weights/v21_best.pt`，本地开发时也可回退到 `runs/v21_augmented/best.pt`。操作细节见 `GUI使用说明.md`。

## 8. 结果解释边界

1. 这是课程规模自定义子集实验，不与官方 leaderboard 或全量训练结果直接比较。
2. ModaNet 类别不均衡，小样本下 belt、sunglasses、scarf/tie 等类别 AP 波动可能很大，应同时报告类别支持数，不只报告总均值。
3. 测试集只在模型与超参数确定后用于最终评价；若反复根据测试集调参，就应重新保留独立测试数据。
4. 不同解冻策略若只有单次运行，结论应写“本设置下观察到”，不要夸大为普遍规律。
5. 域外效果图只能说明定性泛化现象，不能替代留出集定量评价。
6. 原始图片与标注的许可不同，公开 GitHub 默认不提交原图大包；详见 `THIRD_PARTY.md`。

## 9. 源码打包

```powershell
& $py .\scripts\package_release.py
```

在项目同级目录生成 `fashion-instance-v2-code.zip`。脚本执行 CRC 完整性检查，只包含源码、文档、固定 manifest 和 JSON/CSV 审计表，不包含虚拟环境、原图、权重或 runs 结果。本机实际验证记录见 `VALIDATION.md`。

## 10. 断点续训与正式结果

若 partial 已有完整轮次的 `runs/partial/last.pt`，可续训至第 8 轮并自动完成测试与报告：

```powershell
pwsh -NoProfile -File .\scripts\resume_partial.ps1
```

脚本会核对历史轮数；已达到 8 轮时跳过训练，不会从头重跑。heads 已完成的结果也不会被该脚本覆盖。

本机两组正式实验均已完成，最佳方案为 partial：独立 200 张测试图上 bbox AP = 0.448640，mask AP = 0.416017。完整口径、分类别结果和失败分析见 `reports/实验结果摘要.md`，原始汇总见 `reports/experiment_comparison.csv`。

## 11. V2.1 优化对照

V2.1 保留 V2 的数据、模型和 partial 解冻策略，只增加多尺度训练（短边 480/512/576）、轻量颜色扰动、16 轮训练及第 10/14 轮学习率衰减。验证与测试输入仍固定为 512，最佳模型仍只按验证集 mask AP 选择。

```powershell
pwsh -NoProfile -File .\scripts\run_v21.ps1
# 中断后从 runs\v21_augmented\last.pt 续训：
pwsh -NoProfile -File .\scripts\run_v21.ps1 -Resume
```

默认输出为 `runs/v21_augmented` 和 `reports_v21`，不会覆盖 V2 的 heads、partial 或 reports。默认 train.py 参数保持旧行为；只有脚本显式传入的参数才启用 V2.1 增强。

V2.1 已完成 16 轮正式训练，最佳权重来自第 13 轮。独立测试集 bbox AP = 0.481131，mask AP = 0.450147，辅助语义 mIoU = 0.539029。相比 V2 partial，mask AP 绝对提高 0.034130。详见 `reports_v21/V2.1优化结果摘要.md`。

## 12. 二因素消融实验

为区分多尺度与颜色增强的影响，项目提供 2×2 消融：`ab8_base`（均无）、`ab8_scale`、`ab8_color`、`ab8_both`。四组全部重新从相同 COCO 初始化训练 8 轮，使用相同 StepLR、数据划分与随机种子；旧 partial 因曾断点续训，不作为精确消融基线。checkpoint 在学习率推进后保存，保证中断续训不改变调度节点。

```powershell
pwsh -NoProfile -File .\scripts\run_ablation.ps1
# 中断后按各组 history 与 last.pt 续训：
pwsh -NoProfile -File .\scripts\run_ablation.ps1 -Resume
```

结果输出至 `reports_ablation`。除四组逐图指标和训练曲线外，`factorial_effects.csv` 还给出多尺度主效应、颜色主效应与二者交互效应；分析脚本会拒绝学习率序列不一致的结果。

四组 8 轮消融和 16 轮无增强控制均已完成。共同基线 mask AP = 0.417135，16 轮无增强为 0.435523，V2.1 组合增强为 0.450147。8 轮短周期内多尺度/颜色没有独立收益，长周期下组合增强进一步提高结果。完整结论见 `reports_ablation/消融实验结果摘要.md`。

16 轮无增强控制可单独复现或断点续训：

```powershell
pwsh -NoProfile -File .\scripts\run_long_control.ps1
pwsh -NoProfile -File .\scripts\run_long_control.ps1 -Resume
```

## 13. V2.2 固定阈值错误分析

`error_analysis.py` 直接读取最佳 V2.1 模型在200张独立测试图上保存的 COCO 预测和真值，不重新训练、不使用测试集调参。固定置信度0.5、掩码IoU 0.5进行一对一诊断匹配，输出逐预测和逐真值结果、类别混淆、重复检测、背景误检、定位不足、尺寸分组及类别支持关系。该口径用于解释错误，不是 COCO AP 的数学分解。

```powershell
pwsh -NoProfile -File .\scripts\run_error_analysis.ps1
```

实际结果为：1,016个真值实例中正确匹配709个；1,170个阈值以上预测包括222个背景误检、126个定位/掩码重叠不足、70个分类混淆和43个重复检测。小/中/大实例正式 mask AP 分别为0.364301/0.417734/0.442908。详见 `reports_error_analysis/错误分析报告.md`。

## 14. V2.2 关键方案多随机种子

对无增强16轮与组合增强16轮使用42、43、44三个随机种子。已有 seed 42 不重复运行，`run_multiseed.ps1` 只补跑另外四组；每组独立保存并支持 `-Resume`。汇总报告使用样本标准差（n-1），并按相同种子计算增强方案与无增强方案的配对差值。

```powershell
# 完整V2.2流程；已有测试结果和完整轮次会跳过，中断实验自动续训
pwsh -NoProfile -File .\scripts\run_v22.ps1
# 也可分别运行
pwsh -NoProfile -File .\scripts\run_multiseed.ps1 -Resume
pwsh -NoProfile -File .\scripts\summarize_multiseed.ps1
```

六组关键实验均已完成。无增强 mask AP 为 0.437212 ± 0.001883，组合增强为 0.448095 ± 0.002971；组合增强在三个种子上的配对差值分别为 +0.014624、+0.010209、+0.007817，均为正，平均为 +0.010883。bbox AP 平均配对提高 +0.009921。三次重复属于描述性稳定性检查，不声称统计显著性。完整逐次结果见 `reports_multiseed/多随机种子实验报告.md`。

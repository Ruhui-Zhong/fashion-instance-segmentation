"""Build a self-contained course-submission package with code, data, best weight and key results."""
import hashlib
import json
import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT.parent / "fashion-course-submission"
OUTPUT = ROOT.parent / "时尚智能课程项目-上交版.zip"
OLD_EXAMPLES = ROOT / "examples" / "input"

README = r'''# 时尚服装检测与实例分割课程项目——上交版

## 一、项目完成了什么

输入一张时尚人物图片，程序输出每件服装/配饰的类别、检测框、置信度和独立实例掩码。模型为 Mask R-CNN（ResNet-50 FPN），使用 COCO 预训练权重，在 ModaNet 公开人工实例标注上真实微调。

固定数据共 1,400 张图片、7,159 个实例、13 类：训练 1,000 张，验证 200 张，测试 200 张。数据、官方完整训练标注、最佳权重和示例图片均已包含，无需重新下载数据即可评价或训练。

最佳模型：V2.1，最佳权重来自第 13 轮。独立 200 张测试图结果：

| 指标 | 结果 |
|---|---:|
| bbox AP | 0.481131 |
| mask AP | 0.450147 |
| mask AP50 | 0.678828 |
| mask AP75 | 0.518794 |
| 辅助语义 mIoU | 0.539029 |
| 辅助语义 Dice | 0.688376 |
| 边界 F1 | 0.530211 |

消融实验表明：8 轮短周期内多尺度与颜色增强没有独立收益；16 轮及后期学习率衰减使共同基线 mask AP 从 0.417135 提升至 0.435523；在相同 16 轮条件下加入组合增强进一步达到 0.450147。详见 results/消融实验结果摘要.md。

V2.2 进一步完成错误分析与三种子复核。无增强 mask AP 为 0.437212±0.001883，组合增强为 0.448095±0.002971；三个相同种子的配对差值均为正，平均提高0.010883。错误分析包含逐实例分类、混淆矩阵、尺寸分组和类别支持关系。详见 results/multiseed 与 results/error_analysis。三次重复是描述性稳定性检查，不声称统计显著性。

## 二、目录说明

- train.py / evaluate.py / predict.py：训练、独立测试、任意图片预测。
- gui_app.py / 启动GUI.bat / GUI使用说明.md：V2.2 本地可视化界面，支持选图、实时阈值调节和结果保存。
- scripts/：环境安装、数据校验、示例预测和完整实验脚本。
- weights/v21_best.pt：当前最佳正式模型。
- data/：固定图片、官方标注、manifest 与数据审计。
- examples/input：5 张域外示例输入；examples/output_v21 为真实预测输出。
- results/：核心指标、训练曲线、消融表、最佳/最差案例和中文报告。
- tests/：8 项单元测试。
- docs/：开发说明、第三方来源和实际验证记录。

本包是代码与实验部分的上交版，不包含课程论文 Word 和答辩 PPT。

## 三、安装环境

推荐 Windows、Python 3.11、NVIDIA CUDA GPU。解压后在项目根目录执行：

```powershell
pwsh -NoProfile -File .\scripts\setup_env.ps1
```

安装依赖需要网络。若电脑没有 NVIDIA GPU，可安装 CPU 版本依赖后运行，但训练和评价速度会明显降低。

## 四、直接运行示例预测

```powershell
pwsh -NoProfile -File .\scripts\predict_examples.ps1
```

结果写入 outputs/pexels_v21。也可以预测自己的图片：

```powershell
& .\.venv\Scripts\python.exe .\predict.py `
  --checkpoint .\weights\v21_best.pt `
  --input .\examples\input\fashion_1.jpg `
  --output-dir .\outputs\my_prediction `
  --score-threshold 0.5 --device auto
```

输出包括 predictions.json、叠加预测图和 masks/ 下每件实例的独立 PNG 掩码。域外示例没有人工真值，不参与 AP 计算。

## 五、V2.2 图形界面

完成环境安装后，双击 `启动GUI.bat`，或执行 `& .\.venv\Scripts\python.exe .\gui_app.py`。点击“选择图片”和“开始识别”，即可并排查看原图、检测框与实例掩码；识别后可拖动置信度和掩码阈值，保存 PNG 结果图与 JSON 数值记录。详见 `GUI使用说明.md`。

## 六、离线复核数据与独立测试

```powershell
pwsh -NoProfile -File .\scripts\verify_data.ps1
pwsh -NoProfile -File .\scripts\evaluate_v21.ps1
```

verify_data.ps1 会检查 1,400 张图片的解码、尺寸、图片 SHA-256、官方标注 SHA-256 和 split 泄漏。evaluate_v21.ps1 会在同一固定 200 张测试图上重新计算指标，输出至 outputs/reproduced_test。

## 七、重新训练与消融

```powershell
# V2.1 十六轮训练与评价
pwsh -NoProfile -File .\scripts\run_v21.ps1
# 若中断且已产生 last.pt
pwsh -NoProfile -File .\scripts\run_v21.ps1 -Resume

# 四组八轮二因素消融
pwsh -NoProfile -File .\scripts\run_ablation.ps1
# 十六轮无增强控制
pwsh -NoProfile -File .\scripts\run_long_control.ps1

# 利用包内已有测试预测和六组记录，离线重算V2.2错误分析与多种子统计
pwsh -NoProfile -File .\scripts\run_v22.ps1
```

训练需要较多时间，不应把冒烟测试或示例预测指标当成正式结果。测试集不参与训练或选模。

## 八、测试与来源

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s .\tests -v
```

数据为 eBay ModaNet 官方实例标注和 PaperDoll/Chictopia 原图公开镜像；标注许可为 CC BY-NC 4.0，仅限非商业研究，原图权利不随标注许可转移。详细来源见 docs/THIRD_PARTY.md。本项目未使用同课程同学的代码、数据、结果或文档。
'''


def copy(relative: str, destination: str | None = None):
    source = ROOT / relative
    if not source.exists():
        raise FileNotFoundError(source)
    target = DEST / (destination or relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_tree(source: Path, target: Path, predicate=None):
    for path in source.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if predicate is not None and not predicate(path):
            continue
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def main():
    global DEST, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-name", default="fashion-course-submission")
    parser.add_argument("--output-name", default="时尚智能课程项目-上交版.zip")
    args = parser.parse_args()
    DEST = ROOT.parent / args.staging_name
    OUTPUT = ROOT.parent / args.output_name
    if DEST.exists() or OUTPUT.exists():
        raise FileExistsError("Submission output already exists; refusing to overwrite.")
    DEST.mkdir(parents=True)
    (DEST / "README.md").write_text(README, encoding="utf-8")

    root_files = [
        "train.py", "evaluate.py", "predict.py", "prepare_data.py", "prepare_from_archive.py",
        "summarize_dataset.py", "visualize_results.py", "visualize_ground_truth.py",
        "plot_history.py", "compare_experiments.py", "analyze_ablation.py",
        "error_analysis.py", "summarize_multiseed.py", "gui_app.py",
        "启动GUI.bat", "GUI使用说明.md", "requirements.txt", ".gitignore",
    ]
    for name in root_files:
        copy(name)
    copy_tree(ROOT / "fashion_v2", DEST / "fashion_v2", lambda p: p.suffix == ".py")
    copy_tree(ROOT / "tests", DEST / "tests", lambda p: p.suffix == ".py")
    scripts = [
        "setup_env.ps1", "check_setup.py", "run_experiments.ps1", "run_v21.ps1",
        "run_ablation.ps1", "run_long_control.ps1", "smoke_test.ps1", "synthetic_model_check.py",
        "run_error_analysis.ps1", "run_multiseed.ps1", "summarize_multiseed.ps1", "run_v22.ps1",
    ]
    for name in scripts:
        copy(f"scripts/{name}")
    copy("docs/DEVELOPMENT.md")
    copy("docs/THIRD_PARTY.md")
    copy("docs/VALIDATION.md")

    copy("runs/v21_augmented/best.pt", "weights/v21_best.pt")
    copy("runs/v21_augmented/history.jsonl", "results/metrics/v21_history.jsonl")
    (DEST / "weights/README.md").write_text(
        "v21_best.pt 为真实 V2.1 第 13 轮最佳验证模型。测试 bbox AP=0.481131，mask AP=0.450147。\n",
        encoding="utf-8")

    copy("data/raw/modanet/modanet2018_instances_train.json")
    copy("data/raw/modanet/modanet2018_instances_val.json")
    copy("data/processed/manifest.json")
    copy_tree(ROOT / "data/processed/images", DEST / "data/processed/images")
    copy_tree(ROOT / "data/processed/audit", DEST / "data/processed/audit")

    copy_tree(OLD_EXAMPLES, DEST / "examples/input", lambda p: p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    copy_tree(ROOT / "examples" / "output_v21", DEST / "examples/output_v21")

    copy_tree(ROOT / "results", DEST / "results")
    copy_tree(ROOT / "runs/v21_augmented/test/best_cases", DEST / "results/cases/best")
    copy_tree(ROOT / "runs/v21_augmented/test/worst_cases", DEST / "results/cases/worst")
    for name in ("heads", "partial", "v21_augmented", "ab8_base", "ab8_scale", "ab8_color", "ab8_both", "ab16_base"):
        copy(f"runs/{name}/test/metrics.json", f"results/metrics/{name}_test_metrics.json")
        copy(f"runs/{name}/test/per_image_metrics.csv", f"results/metrics/{name}_per_image.csv")

    # Preserve compact run records so run_v22.ps1 can reproduce analyses offline without retraining.
    multiseed_runs = (
        "ab16_base", "ab16_base_seed43", "ab16_base_seed44",
        "v21_augmented", "v21_augmented_seed43", "v21_augmented_seed44",
    )
    for name in multiseed_runs:
        copy(f"runs/{name}/history.jsonl")
        copy(f"runs/{name}/run_config.json")
        copy(f"runs/{name}/test/metrics.json")
    for name in ("predictions_coco.json", "ground_truth.json", "per_image_metrics.csv",
                 "per_image_metrics.json", "coco_summary.txt"):
        copy(f"runs/v21_augmented/test/{name}")

    verify_script = r'''$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python (Join-Path $Root 'summarize_dataset.py') `
  --images (Join-Path $Root 'data\processed\images') `
  --annotations (Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json') `
  --manifest (Join-Path $Root 'data\processed\manifest.json') `
  --output-dir (Join-Path $Root 'outputs\verified_data') --verify-hashes
if ($LASTEXITCODE -ne 0) { throw "Data verification failed: $LASTEXITCODE" }
'''
    predict_script = r'''$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python (Join-Path $Root 'predict.py') `
  --checkpoint (Join-Path $Root 'weights\v21_best.pt') `
  --input (Join-Path $Root 'examples\input') `
  --output-dir (Join-Path $Root 'outputs\pexels_v21') `
  --score-threshold 0.5 --device auto
if ($LASTEXITCODE -ne 0) { throw "Prediction failed: $LASTEXITCODE" }
'''
    evaluate_script = r'''$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python (Join-Path $Root 'evaluate.py') `
  --checkpoint (Join-Path $Root 'weights\v21_best.pt') `
  --images (Join-Path $Root 'data\processed\images') `
  --annotations (Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json') `
  --manifest (Join-Path $Root 'data\processed\manifest.json') `
  --split test --output-dir (Join-Path $Root 'outputs\reproduced_test')
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $LASTEXITCODE" }
'''
    (DEST / "scripts/verify_data.ps1").write_text(verify_script, encoding="utf-8")
    (DEST / "scripts/predict_examples.ps1").write_text(predict_script, encoding="utf-8")
    (DEST / "scripts/evaluate_v21.ps1").write_text(evaluate_script, encoding="utf-8")

    files = [path for path in DEST.rglob("*") if path.is_file()]
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, Path(DEST.name) / path.relative_to(DEST))
    with zipfile.ZipFile(OUTPUT) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"CRC check failed: {bad}")
        count = len(archive.namelist())
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    OUTPUT.with_suffix(".sha256.txt").write_text(f"{digest}  {OUTPUT.name}\n", encoding="utf-8")
    print(json.dumps({"directory": str(DEST), "zip": str(OUTPUT), "files": count,
                      "bytes": OUTPUT.stat().st_size, "sha256": digest, "crc_check": "passed"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Summarize paired multi-seed runs using sample standard deviation (n-1)."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = {
    "bbox_AP": ("bbox", "AP"), "bbox_AP50": ("bbox", "AP50"),
    "mask_AP": ("segm", "AP"), "mask_AP50": ("segm", "AP50"),
    "mask_AP75": ("segm", "AP75"),
}
AUX_METRICS = {
    "semantic_mIoU": ("semantic_at_score_threshold", "mIoU"),
    "semantic_Dice": ("semantic_at_score_threshold", "mean_Dice"),
    "boundary_F1": ("semantic_at_score_threshold", "mean_boundary_F1"),
}
ALL_METRICS = {**METRICS, **AUX_METRICS}


def read_history(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Aggregate real runs across paired random seeds")
    parser.add_argument("--run", action="append", required=True,
                        help="scheme:seed=run_directory; repeat for every run")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, histories = [], {}
    seen = set()
    for specification in args.run:
        left, directory = specification.split("=", 1)
        scheme, seed_text = left.rsplit(":", 1)
        seed = int(seed_text)
        run_dir = Path(directory)
        if (scheme, seed) in seen:
            raise ValueError(f"Duplicate scheme/seed: {scheme}/{seed}")
        seen.add((scheme, seed))
        with (run_dir / "test" / "metrics.json").open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        history = read_history(run_dir / "history.jsonl")
        histories[(scheme, seed)] = history
        metrics = payload["metrics"]
        row = {"scheme": scheme, "seed": seed, "run_directory": str(run_dir),
               "best_epoch": int(payload["metadata"]["checkpoint_epoch"]) + 1,
               "best_validation_mask_AP": max(item["validation"]["segm"]["AP"] for item in history
                                               if "validation" in item)}
        for name, (section, key) in ALL_METRICS.items():
            row[name] = float(metrics[section][key])
        rows.append(row)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scheme"]].append(row)
    summary_rows = []
    for scheme, group in sorted(grouped.items()):
        group = sorted(group, key=lambda row: row["seed"])
        result = {"scheme": scheme, "runs": len(group),
                  "seeds": ";".join(str(row["seed"]) for row in group)}
        for name in ALL_METRICS:
            values = np.array([row[name] for row in group], dtype=np.float64)
            result[f"{name}_mean"] = float(values.mean())
            result[f"{name}_sample_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            result[f"{name}_min"] = float(values.min())
            result[f"{name}_max"] = float(values.max())
        summary_rows.append(result)

    paired_rows = []
    if {"ab16_base", "v21_augmented"}.issubset(grouped):
        base = {row["seed"]: row for row in grouped["ab16_base"]}
        augmented = {row["seed"]: row for row in grouped["v21_augmented"]}
        common_seeds = sorted(set(base) & set(augmented))
        for seed in common_seeds:
            pair = {"seed": seed}
            for name in ALL_METRICS:
                pair[f"augmented_minus_base_{name}"] = augmented[seed][name] - base[seed][name]
            paired_rows.append(pair)
        paired_summary = {"seeds": common_seeds, "runs_per_scheme": len(common_seeds)}
        for name in ALL_METRICS:
            values = np.array([row[f"augmented_minus_base_{name}"] for row in paired_rows])
            paired_summary[name] = {"mean_difference": float(values.mean()),
                                    "sample_std_of_difference": float(values.std(ddof=1)),
                                    "all_positive": bool(np.all(values > 0)),
                                    "individual_differences": values.tolist()}
    else:
        paired_summary = {"note": "Both ab16_base and v21_augmented are required for pairing."}

    with (args.output_dir / "per_seed_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["scheme"], row["seed"])))
    with (args.output_dir / "seed_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.output_dir / "paired_differences.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        if paired_rows:
            writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
            writer.writeheader()
            writer.writerows(paired_rows)
    payload = {"per_seed": rows, "summary": summary_rows, "paired_comparison": paired_summary,
               "statistics_note": "Mean and sample standard deviation (ddof=1); three seeds are descriptive, not proof of statistical significance."}
    with (args.output_dir / "multiseed_results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    schemes = [row["scheme"] for row in summary_rows]
    x = np.arange(len(schemes))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, metric in zip(axes, ("mask_AP", "bbox_AP")):
        means = [next(row for row in summary_rows if row["scheme"] == scheme)[f"{metric}_mean"]
                 for scheme in schemes]
        errors = [next(row for row in summary_rows if row["scheme"] == scheme)[f"{metric}_sample_std"]
                  for scheme in schemes]
        axis.bar(x, means, yerr=errors, capsize=5, color=["#287d8e", "#d1495b"][:len(schemes)])
        for index, scheme in enumerate(schemes):
            values = [row[metric] for row in grouped[scheme]]
            axis.scatter(np.full(len(values), index), values, color="black", zorder=3, s=22)
        axis.set_xticks(x, schemes)
        axis.set(title=f"Test {metric}: mean ± sample SD", ylim=(0, 1))
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_dir / "multiseed_metrics.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, scheme in zip(axes, ("ab16_base", "v21_augmented")):
        for (item_scheme, seed), history in sorted(histories.items()):
            if item_scheme != scheme:
                continue
            epochs = [item["epoch"] + 1 for item in history if "validation" in item]
            values = [item["validation"]["segm"]["AP"] for item in history if "validation" in item]
            axis.plot(epochs, values, marker="o", markersize=3, label=f"seed {seed}")
        axis.set(title=f"{scheme}: validation mask AP", xlabel="Epoch", ylim=(0, 1))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Validation mask AP")
    fig.tight_layout()
    fig.savefig(args.output_dir / "multiseed_training_curves.png", dpi=180)
    plt.close(fig)

    base_summary = next(row for row in summary_rows if row["scheme"] == "ab16_base")
    aug_summary = next(row for row in summary_rows if row["scheme"] == "v21_augmented")
    mask_pair = paired_summary["mask_AP"]
    bbox_pair = paired_summary["bbox_AP"]
    seed_tables = {}
    for scheme in ("ab16_base", "v21_augmented"):
        seed_tables[scheme] = "\n".join(
            f"| {row['seed']} | {row['best_epoch']} | {row['mask_AP']:.6f} | {row['bbox_AP']:.6f} |"
            for row in sorted(grouped[scheme], key=lambda row: row["seed"]))
    pair_text = "；".join(f"seed {seed}: {delta:+.6f}" for seed, delta in
                         zip(paired_summary["seeds"], mask_pair["individual_differences"]))
    report = f"""# V2.2 关键实验多随机种子报告

## 实验设计

两个方案均使用相同的1,000张训练图、200张验证图、200张测试图、16轮训练以及第10/14轮学习率衰减。无增强方案为 ab16_base；组合增强方案为 v21_augmented，使用480/512/576多尺度训练及轻量颜色扰动。随机种子为42、43、44，验证集mask AP用于选模，测试集只用于最终评价。

每个随机种子对应一次完整训练。结果报告均值、样本标准差（n-1）、最小值和最大值；三次重复属于描述性稳定性检查，**不构成统计显著性证明**。

## 无增强16轮

| 种子 | 最佳轮次 | 测试mask AP | 测试bbox AP |
|---|---:|---:|---:|
{seed_tables['ab16_base']}

mask AP：{base_summary['mask_AP_mean']:.6f} ± {base_summary['mask_AP_sample_std']:.6f}；bbox AP：{base_summary['bbox_AP_mean']:.6f} ± {base_summary['bbox_AP_sample_std']:.6f}。

## 多尺度＋颜色增强16轮

| 种子 | 最佳轮次 | 测试mask AP | 测试bbox AP |
|---|---:|---:|---:|
{seed_tables['v21_augmented']}

mask AP：{aug_summary['mask_AP_mean']:.6f} ± {aug_summary['mask_AP_sample_std']:.6f}；bbox AP：{aug_summary['bbox_AP_mean']:.6f} ± {aug_summary['bbox_AP_sample_std']:.6f}。

## 相同种子的配对比较

组合增强相对无增强的mask AP差值：{pair_text}。平均差值为 {mask_pair['mean_difference']:+.6f}，差值的样本标准差为 {mask_pair['sample_std_of_difference']:.6f}；三个种子的差值是否均为正：{mask_pair['all_positive']}。

bbox AP平均配对差值为 {bbox_pair['mean_difference']:+.6f}，差值样本标准差为 {bbox_pair['sample_std_of_difference']:.6f}；三个种子的差值是否均为正：{bbox_pair['all_positive']}。

因此，可以报告三个种子上的实际一致性和波动范围，但不能仅凭三次运行声称总体统计显著。每次运行的原始指标、最佳轮次、逐轮验证曲线和配对差值均随报告保存。
"""
    (args.output_dir / "多随机种子实验报告.md").write_text(report, encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(paired_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

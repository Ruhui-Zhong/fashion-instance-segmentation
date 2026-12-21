import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Compare real test metrics from multiple fine-tuning runs")
    parser.add_argument("--experiment", action="append", required=True,
                        help="name=evaluation_directory_containing_metrics.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    experiments = {}
    rows = []
    for specification in args.experiment:
        name, directory = specification.split("=", 1)
        with (Path(directory) / "metrics.json").open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        metrics = payload["metrics"]
        experiments[name] = metrics
        row = {
            "experiment": name,
            "bbox_AP": metrics["bbox"]["AP"], "bbox_AP50": metrics["bbox"]["AP50"],
            "mask_AP": metrics["segm"]["AP"], "mask_AP50": metrics["segm"]["AP50"],
            "mask_AP75": metrics["segm"]["AP75"],
            "semantic_mIoU": metrics["semantic_at_score_threshold"]["mIoU"],
            "semantic_Dice": metrics["semantic_at_score_threshold"]["mean_Dice"],
            "boundary_F1": metrics["semantic_at_score_threshold"]["mean_boundary_F1"],
            "seconds_per_image": metrics["latency"]["mean_seconds_per_image"],
            "images": payload["metadata"].get("images"),
        }
        rows.append(row)
    with (args.output_dir / "experiment_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "experiment_comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    first = next(iter(experiments.values()))
    semantic_classes = first["semantic_at_score_threshold"]["per_class"]
    category_ids = sorted(int(v) for v in semantic_classes)
    names = [semantic_classes[str(v)]["name"] for v in category_ids]
    x = np.arange(len(category_ids))
    width = 0.8 / len(experiments)
    fig, axis = plt.subplots(figsize=(max(11, len(category_ids) * 0.9), 5))
    for index, (name, metrics) in enumerate(experiments.items()):
        values = [metrics["segm"]["per_class"][str(v)]["AP"] for v in category_ids]
        values = [np.nan if v < 0 else v for v in values]
        axis.bar(x + index * width - 0.4 + width / 2, values, width, label=name)
    axis.set_xticks(x, names, rotation=40, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("COCO instance mask AP")
    axis.set_title("Per-class mask AP on the held-out test split")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "per_class_mask_ap.png", dpi=180)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_history(path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(description="Plot real train/validation histories from one or more runs")
    parser.add_argument("--run", action="append", required=True,
                        help="name=run_directory; repeat for comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    rows = []
    for specification in args.run:
        name, directory = specification.split("=", 1)
        history = read_history(Path(directory) / "history.jsonl")
        epochs = [r["epoch"] + 1 for r in history]
        losses = [r["train"]["loss"] for r in history]
        axes[0].plot(epochs, losses, marker="o", label=name)
        val_epochs = [r["epoch"] + 1 for r in history if "validation" in r]
        bbox_ap = [r["validation"]["bbox"]["AP"] for r in history if "validation" in r]
        mask_ap = [r["validation"]["segm"]["AP"] for r in history if "validation" in r]
        axes[1].plot(val_epochs, bbox_ap, marker="o", linestyle="--", label=f"{name} bbox")
        axes[1].plot(val_epochs, mask_ap, marker="o", label=f"{name} mask")
        for record in history:
            rows.append({"run": name, "epoch": record["epoch"] + 1,
                         "train_loss": record["train"]["loss"],
                         "val_bbox_AP": record.get("validation", {}).get("bbox", {}).get("AP"),
                         "val_mask_AP": record.get("validation", {}).get("segm", {}).get("AP")})
    axes[0].set(xlabel="Epoch", ylabel="Training loss", title="Training loss")
    axes[1].set(xlabel="Epoch", ylabel="COCO AP", title="Validation AP", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "training_curves.png", dpi=180)
    with (args.output_dir / "history_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved training curves to {args.output_dir}")


if __name__ == "__main__":
    main()

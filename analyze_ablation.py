"""Analyze a 2x2 augmentation ablation without changing the held-out evaluation."""
import csv
import json
from pathlib import Path

RUN_NAMES = ("ab8_base", "ab8_scale", "ab8_color", "ab8_both")
METRICS = {
    "bbox_AP": ("bbox", "AP"),
    "mask_AP": ("segm", "AP"),
    "mask_AP50": ("segm", "AP50"),
    "mask_AP75": ("segm", "AP75"),
    "semantic_mIoU": ("semantic_at_score_threshold", "mIoU"),
    "semantic_Dice": ("semantic_at_score_threshold", "mean_Dice"),
    "boundary_F1": ("semantic_at_score_threshold", "mean_boundary_F1"),
}


def factorial_effect(y00: float, y10: float, y01: float, y11: float) -> dict[str, float]:
    """A=multi-scale, B=color; y00 baseline, y10 A, y01 B, y11 both."""
    return {
        "multi_scale_main_effect": ((y10 - y00) + (y11 - y01)) / 2,
        "color_main_effect": ((y01 - y00) + (y11 - y10)) / 2,
        "interaction_effect": y11 - y10 - y01 + y00,
    }


def main():
    root = Path(__file__).resolve().parent
    output = root / "reports_ablation"
    output.mkdir(exist_ok=True)
    values = {}
    histories = {}
    for name in RUN_NAMES:
        run = root / "runs" / name
        with (run / "test" / "metrics.json").open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        values[name] = {key: payload["metrics"][group][field] for key, (group, field) in METRICS.items()}
        with (run / "history.jsonl").open("r", encoding="utf-8") as handle:
            history = [json.loads(line) for line in handle if line.strip()]
        if len(history) != 8:
            raise ValueError(f"{name}: expected 8 epochs, found {len(history)}")
        best = max(history, key=lambda row: row["validation"]["segm"]["AP"])
        histories[name] = {"epochs": 8, "best_epoch": best["epoch"] + 1,
                           "best_val_mask_AP": best["validation"]["segm"]["AP"],
                           "learning_rates": [row["lr"] for row in history]}

    reference_lrs = histories["ab8_base"]["learning_rates"]
    for name in RUN_NAMES[1:]:
        if histories[name]["learning_rates"] != reference_lrs:
            raise ValueError(f"{name}: learning-rate schedule differs from ab8_base")

    with (output / "ablation_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["experiment", "multi_scale", "color"] + list(METRICS) + list(next(iter(histories.values())))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in RUN_NAMES:
            writer.writerow({"experiment": name,
                             "multi_scale": int(name in {"ab8_scale", "ab8_both"}),
                             "color": int(name in {"ab8_color", "ab8_both"}),
                             **values[name], **histories[name]})

    effects = []
    for metric in METRICS:
        y00 = values["ab8_base"][metric]
        y10 = values["ab8_scale"][metric]
        y01 = values["ab8_color"][metric]
        y11 = values["ab8_both"][metric]
        effects.append({"metric": metric, "baseline": y00, "ab8_scale": y10,
                        "ab8_color": y01, "both": y11, "scale_delta": y10 - y00,
                        "color_delta": y01 - y00, "both_delta": y11 - y00,
                        **factorial_effect(y00, y10, y01, y11)})
    with (output / "factorial_effects.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(effects[0]))
        writer.writeheader()
        writer.writerows(effects)
    with (output / "ablation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"design": "2x2; A=multi-scale, B=color; all runs 8 epochs and seed 42",
                   "runs": histories, "test_metrics": values, "effects": effects}, handle,
                  ensure_ascii=False, indent=2)
    print(json.dumps(effects, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

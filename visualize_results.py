import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fashion_v2.dataset import ModaNetDataset, collate_fn
from fashion_v2.model import load_checkpoint
from fashion_v2.visualize import save_comparison
from train import resolve_device


def read_metrics(path):
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return {int(row["image_id"]): row for row in csv.DictReader(handle)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Save GT/prediction comparisons and automatic failure tags")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-image-csv", type=Path)
    parser.add_argument("--selection", choices=["best", "worst", "random", "all"], default="worst")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = ModaNetDataset(args.images, args.annotations, args.manifest, args.split, train=False)
    metrics = read_metrics(args.per_image_csv)
    ids = [int(record["id"]) for record in dataset.records]
    if args.selection in {"best", "worst"}:
        missing = set(ids) - set(metrics)
        if missing:
            raise ValueError("Best/worst selection needs per-image metrics for the entire chosen split")
        ids.sort(key=lambda image_id: float(metrics[image_id]["mIoU"]), reverse=args.selection == "best")
        ids = ids[:args.top_k]
    elif args.selection == "random":
        ids = random.Random(args.seed).sample(ids, min(args.top_k, len(ids)))
    selected = set(ids)
    dataset.records = [r for r in dataset.records if int(r["id"]) in selected]
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint(str(args.checkpoint), device)
    model.eval()
    category_names = {0: "background", **dataset.category_names}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for images, targets in loader:
        image, target = images[0], targets[0]
        image_id = int(target["image_id"].item())
        output = model([image.to(device)])[0]
        output = {key: value.cpu() for key, value in output.items()}
        filename = f"{args.selection}_{image_id:07d}.png"
        save_comparison(image, target, output, args.output_dir / filename, category_names,
                        args.score_threshold, args.mask_threshold)
        pred_count = int((output["scores"] >= args.score_threshold).sum())
        gt_count = int(target["labels"].numel())
        tags = []
        if pred_count == 0 and gt_count > 0:
            tags.append("all_instances_missed_at_threshold")
        if pred_count > 2 * gt_count + 2:
            tags.append("possible_over_detection")
        if metrics and float(metrics[image_id]["mIoU"]) < 0.3:
            tags.append("low_semantic_overlap")
        manifest.append({
            "image_id": image_id, "file": filename,
            "metrics": metrics.get(image_id), "gt_instances": gt_count,
            "pred_instances": pred_count, "automatic_tags": tags,
            "note": "Tags are screening hints, not a substitute for visual inspection.",
        })
        print(f"saved {filename}", flush=True)
    with (args.output_dir / "selection.json").open("w", encoding="utf-8") as handle:
        json.dump({"checkpoint_epoch": checkpoint.get("epoch"), "selection": args.selection,
                   "images": manifest}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

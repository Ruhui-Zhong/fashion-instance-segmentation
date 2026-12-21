import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fashion_v2.dataset import ModaNetDataset, collate_fn
from fashion_v2.metrics import evaluate_model, save_evaluation
from fashion_v2.model import load_checkpoint
from train import resolve_device


def main():
    parser = argparse.ArgumentParser(description="Evaluate bbox AP, mask AP and semantic mask metrics")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--boundary-tolerance", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    device = resolve_device(args.device)
    dataset = ModaNetDataset(args.images, args.annotations, args.manifest, args.split, train=False)
    records = dataset.records[:args.limit] if args.limit else dataset.records
    if len(records) != len(dataset):
        dataset.records = records
        dataset.image_ids = [int(r["id"]) for r in records]
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers,
                        collate_fn=collate_fn, pin_memory=device.type == "cuda")
    model, checkpoint = load_checkpoint(str(args.checkpoint), device)
    category_names = {0: "background", **dataset.category_names}
    result = evaluate_model(
        model, loader, args.annotations, records, device, category_names,
        score_threshold=args.score_threshold, mask_threshold=args.mask_threshold,
        boundary_tolerance=args.boundary_tolerance,
    )
    metadata = {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.split, "images": len(records),
        "device": str(device), "score_threshold": args.score_threshold,
        "mask_threshold": args.mask_threshold,
        "note": "AP is instance-level COCO evaluation; semantic metrics are auxiliary projections.",
    }
    save_evaluation(result, args.output_dir, metadata)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

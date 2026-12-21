import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fashion_v2.dataset import ModaNetDataset, collate_fn
from fashion_v2.engine import train_one_epoch
from fashion_v2.metrics import evaluate_model, save_evaluation
from fashion_v2.model import build_model, optimizer_for


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(name)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Mask R-CNN on a fixed ModaNet subset")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--freeze", choices=["heads", "partial", "full"], default="partial")
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=768)
    parser.add_argument("--train-min-sizes", type=int, nargs="+", default=None,
                        help="Optional random training scales; validation remains min-size")
    parser.add_argument("--photometric", action="store_true",
                        help="Enable mild brightness/contrast/saturation augmentation")
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=None,
                        help="Epoch indices after which LR decays; default preserves StepLR baseline")
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.accumulation_steps <= 0:
        raise ValueError("epochs, batch-size and accumulation-steps must be positive")
    if args.train_min_sizes and any(size <= 0 for size in args.train_min_sizes):
        raise ValueError("train-min-sizes must be positive")
    if args.lr_milestones and any(epoch <= 0 or epoch >= args.epochs for epoch in args.lr_milestones):
        raise ValueError("lr-milestones must be between 1 and epochs - 1")
    if not 0 < args.lr_gamma <= 1:
        raise ValueError("lr-gamma must be in (0, 1]")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2, default=str)

    train_dataset = ModaNetDataset(
        args.images, args.annotations, args.manifest, "train", train=True,
        photometric=args.photometric,
    )
    val_dataset = ModaNetDataset(args.images, args.annotations, args.manifest, "val", train=False)
    if args.limit_train:
        train_dataset = Subset(train_dataset, list(range(min(args.limit_train, len(train_dataset)))))
    if args.limit_val:
        val_dataset = Subset(val_dataset, list(range(min(args.limit_val, len(val_dataset)))))
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        collate_fn=collate_fn, generator=generator, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=args.workers,
        collate_fn=collate_fn, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    base_train_dataset = train_dataset.dataset if isinstance(train_dataset, Subset) else train_dataset
    category_names = {0: "background", **base_train_dataset.category_names}
    records = (val_dataset.dataset.records if isinstance(val_dataset, Subset) else val_dataset.records)
    if isinstance(val_dataset, Subset):
        records = [records[index] for index in val_dataset.indices]

    model = build_model(
        pretrained=not args.no_pretrained, min_size=args.min_size,
        max_size=args.max_size, freeze=args.freeze,
    )
    model.to(device)
    optimizer = optimizer_for(model, args.lr, args.weight_decay)
    if args.lr_milestones:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.lr_milestones, gamma=args.lr_gamma
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, args.epochs // 3), gamma=args.lr_gamma
        )
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    start_epoch, best_ap = 0, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["lr_scheduler"])
        if scaler is not None and checkpoint.get("amp_scaler") is not None:
            scaler.load_state_dict(checkpoint["amp_scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_ap = float(checkpoint.get("best_metric", -1.0))
        if checkpoint.get("loader_generator") is not None:
            generator.set_state(checkpoint["loader_generator"])
        print(f"resumed from epoch {start_epoch}", flush=True)

    environment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": __import__("sys").version,
        "torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "amp": use_amp, "args": vars(args),
        "train_images": len(train_dataset), "val_images": len(val_dataset),
        "trainable_parameters": model.trainable_parameter_count,
        "total_parameters": model.total_parameter_count,
    }
    with (args.output_dir / "environment.json").open("w", encoding="utf-8") as handle:
        json.dump(environment, handle, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(environment, ensure_ascii=False, default=str, indent=2), flush=True)

    history_path = args.output_dir / "history.jsonl"
    for epoch in range(start_epoch, args.epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        evaluation_min_size = model.transform.min_size
        if args.train_min_sizes:
            model.transform.min_size = tuple(args.train_min_sizes)
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, scaler, args.accumulation_steps
        )
        model.transform.min_size = evaluation_min_size
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train": train_metrics}
        print(f"epoch={epoch} train={train_metrics}", flush=True)
        current_ap = None
        if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs):
            evaluation = evaluate_model(
                model, val_loader, args.annotations, records, device, category_names,
                score_threshold=args.score_threshold, warmup=1,
            )
            current_ap = evaluation["metrics"]["segm"]["AP"]
            record["validation"] = evaluation["metrics"]
            epoch_dir = args.output_dir / "validation" / f"epoch_{epoch:02d}"
            save_evaluation(evaluation, epoch_dir, metadata={"epoch": epoch, "split": "val"})
            print(f"epoch={epoch} val_mask_AP={current_ap:.6f} val_bbox_AP={evaluation['metrics']['bbox']['AP']:.6f}", flush=True)

        scheduler.step()
        payload = {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "lr_scheduler": scheduler.state_dict(), "best_metric": max(best_ap, current_ap or -1),
            "amp_scaler": scaler.state_dict() if scaler is not None else None,
            "loader_generator": generator.get_state(),
            "args": vars(args), "categories": train_dataset.dataset.categories
            if isinstance(train_dataset, Subset) else train_dataset.categories,
            "torch_version": torch.__version__,
        }
        save_checkpoint(args.output_dir / "last.pt", payload)
        if current_ap is not None and current_ap > best_ap:
            best_ap = current_ap
            payload["best_metric"] = best_ap
            save_checkpoint(args.output_dir / "best.pt", payload)
        if current_ap is not None:
            best_ap = max(best_ap, current_ap)
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"training complete; best validation mask AP={best_ap}", flush=True)


if __name__ == "__main__":
    main()

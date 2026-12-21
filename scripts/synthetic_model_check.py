"""Software-only synthetic model check; never use these values as experiment results."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fashion_v2.dataset import ModaNetDataset, collate_fn
from fashion_v2.engine import train_one_epoch
from fashion_v2.metrics import evaluate_model
from fashion_v2.model import build_model, optimizer_for


def main():
    torch.manual_seed(7)
    with tempfile.TemporaryDirectory(prefix="fashion_v2_synthetic_") as temporary:
        root = Path(temporary)
        images_dir = root / "images"
        images_dir.mkdir()
        images, annotations, records = [], [], []
        for image_id in (1, 2):
            array = np.zeros((64, 64, 3), dtype=np.uint8)
            array[8:40, 8:40] = (220, 180, 160)
            file_name = f"{image_id:07d}.jpg"
            Image.fromarray(array).save(images_dir / file_name)
            images.append({"id": image_id, "file_name": file_name, "width": 64, "height": 64})
            annotations.append({
                "id": image_id, "image_id": image_id, "category_id": 1,
                "segmentation": [[8, 8, 40, 8, 40, 40, 8, 40]],
                "bbox": [8, 8, 32, 32], "area": 1024, "iscrowd": 0,
            })
            records.append({"id": image_id, "file_name": file_name,
                            "width": 64, "height": 64, "split": "train"})
        annotation_path = root / "annotations.json"
        manifest_path = root / "manifest.json"
        annotation_path.write_text(json.dumps({
            "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "garment"}],
        }), encoding="utf-8")
        manifest_path.write_text(json.dumps({
            "categories": [{"id": 1, "name": "garment"}],
            "splits": {"train": records, "val": records, "test": records},
        }), encoding="utf-8")
        train_data = ModaNetDataset(images_dir, annotation_path, manifest_path, "train", train=True)
        eval_data = ModaNetDataset(images_dir, annotation_path, manifest_path, "val", train=False)
        model = build_model(num_classes=2, pretrained=False, min_size=64, max_size=128, freeze="heads")
        optimizer = optimizer_for(model, 0.001, 0.0001)
        train_metrics = train_one_epoch(
            model, DataLoader(train_data, batch_size=1, collate_fn=collate_fn),
            optimizer, torch.device("cpu"),
        )
        result = evaluate_model(
            model, DataLoader(eval_data, batch_size=1, collate_fn=collate_fn),
            annotation_path, records, torch.device("cpu"), {0: "background", 1: "garment"},
            warmup=0,
        )
        print(json.dumps({
            "status": "synthetic software check passed",
            "train_loss": train_metrics["loss"],
            "bbox_AP": result["metrics"]["bbox"]["AP"],
            "mask_AP": result["metrics"]["segm"]["AP"],
            "warning": "Random/synthetic values are NOT course experiment results.",
        }, indent=2))


if __name__ == "__main__":
    main()

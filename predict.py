import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from pycocotools import mask as mask_utils
from torchvision.transforms import functional as F

from fashion_v2.constants import IMAGE_SUFFIXES
from fashion_v2.model import load_checkpoint
from fashion_v2.visualize import save_prediction_visual
from train import resolve_device


def list_images(input_path: Path):
    if input_path.is_file():
        return [input_path]
    return sorted(path for path in input_path.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Predict clothing boxes, labels, scores and independent masks")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-detections", type=int, default=30)
    args = parser.parse_args()
    device = resolve_device(args.device)
    paths = list_images(args.input)
    if not paths:
        raise FileNotFoundError(f"No supported images found at {args.input}")
    model, checkpoint = load_checkpoint(str(args.checkpoint), device)
    model.eval()
    categories = checkpoint["categories"]
    category_names = {0: "background", **{int(c["id"]): c["name"] for c in categories}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    latencies = []

    for path in paths:
        with Image.open(path) as source:
            image_pil = ImageOps.exif_transpose(source).convert("RGB")
        image = F.to_tensor(image_pil)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        output = model([image.to(device)])[0]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency = time.perf_counter() - started
        output = {key: value.cpu() for key, value in output.items()}
        latencies.append(latency)
        keep = output["scores"] >= args.score_threshold
        indices = torch.where(keep)[0][:args.max_detections]
        stem = path.stem
        mask_dir = args.output_dir / "masks" / stem
        mask_dir.mkdir(parents=True, exist_ok=True)
        detections = []
        for rank, index_tensor in enumerate(indices, start=1):
            index = int(index_tensor)
            category_id = int(output["labels"][index])
            score = float(output["scores"][index])
            mask = (output["masks"][index, 0].numpy() >= args.mask_threshold).astype(np.uint8)
            mask_name = f"{rank:02d}_{category_names[category_id].replace('/', '_')}_{score:.3f}.png"
            Image.fromarray(mask * 255, mode="L").save(mask_dir / mask_name)
            rle = mask_utils.encode(np.asfortranarray(mask))
            rle["counts"] = rle["counts"].decode("ascii")
            detections.append({
                "instance": rank, "category_id": category_id,
                "category": category_names[category_id], "score": score,
                "box_xyxy": [float(v) for v in output["boxes"][index].tolist()],
                "mask_area_pixels": int(mask.sum()),
                "mask_file": str(Path("masks") / stem / mask_name),
                "mask_rle": rle,
            })
        save_prediction_visual(image, output, args.output_dir / f"{stem}_prediction.png",
                               category_names, args.score_threshold, args.mask_threshold)
        all_results.append({
            "image": str(path), "width": image_pil.width, "height": image_pil.height,
            "inference_seconds": latency, "detections": detections,
        })
        print(f"{path.name}: {len(detections)} instances, {latency:.4f}s", flush=True)

    payload = {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device), "score_threshold": args.score_threshold,
        "mask_threshold": args.mask_threshold,
        "mean_inference_seconds": float(np.mean(latencies)),
        "images": all_results,
    }
    with (args.output_dir / "predictions.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"saved results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

import contextlib
import csv
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy import ndimage

from .dataset import load_json, segmentation_to_mask

COCO_STAT_NAMES = [
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large",
]


def build_coco_ground_truth(annotation_file, records):
    source = load_json(annotation_file)
    image_ids = {int(record["id"]) for record in records}
    record_by_id = {int(record["id"]): record for record in records}
    images = [image for image in source["images"] if int(image["id"]) in image_ids]
    annotations = []
    for original in source["annotations"]:
        image_id = int(original["image_id"])
        if image_id not in image_ids:
            continue
        record = record_by_id[image_id]
        mask = segmentation_to_mask(original["segmentation"], record["height"], record["width"])
        if mask.sum() == 0:
            continue
        annotation = dict(original)
        segmentation = annotation["segmentation"]
        if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), bytes):
            annotation["segmentation"] = {
                **segmentation, "counts": segmentation["counts"].decode("ascii")
            }
        annotation["bbox"] = [float(v) for v in mask_utils.toBbox(
            mask_utils.encode(np.asfortranarray(mask))
        )]
        annotation["area"] = float(mask.sum())
        annotations.append(annotation)
    dataset = {
        "info": {"description": "Verified custom ModaNet subset; boxes recomputed from masks"},
        "images": images,
        "annotations": annotations,
        "categories": source["categories"],
    }
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    return coco, dataset


def semantic_update(target, output, category_ids, score_threshold, mask_threshold, boundary_tolerance):
    """Accumulate semantic projections of instance predictions; AP remains instance-level."""
    gt_masks = target["masks"].cpu().numpy().astype(bool)
    gt_labels = target["labels"].cpu().numpy()
    pred_masks = (output["masks"][:, 0].cpu().numpy() >= mask_threshold)
    pred_labels = output["labels"].cpu().numpy()
    pred_scores = output["scores"].cpu().numpy()
    keep = pred_scores >= score_threshold
    pred_masks, pred_labels, pred_scores = pred_masks[keep], pred_labels[keep], pred_scores[keep]

    height, width = gt_masks.shape[-2:]
    gt_semantic = np.zeros((height, width), dtype=np.int16)
    for label, mask in zip(gt_labels, gt_masks):
        gt_semantic[mask] = int(label)
    pred_semantic = np.zeros((height, width), dtype=np.int16)
    for index in np.argsort(pred_scores):
        pred_semantic[pred_masks[index]] = int(pred_labels[index])

    values = {}
    per_image = {}
    for category_id in category_ids:
        gt = gt_semantic == category_id
        pred = pred_semantic == category_id
        if not gt.any() and not pred.any():
            continue
        intersection = int(np.logical_and(gt, pred).sum())
        union = int(np.logical_or(gt, pred).sum())
        gt_count, pred_count = int(gt.sum()), int(pred.sum())
        iou = intersection / union if union else 1.0
        dice = 2 * intersection / (gt_count + pred_count) if gt_count + pred_count else 1.0

        gt_boundary = gt & ~ndimage.binary_erosion(gt)
        pred_boundary = pred & ~ndimage.binary_erosion(pred)
        near_gt = ndimage.binary_dilation(gt_boundary, iterations=boundary_tolerance)
        near_pred = ndimage.binary_dilation(pred_boundary, iterations=boundary_tolerance)
        matched_pred = int(np.logical_and(pred_boundary, near_gt).sum())
        matched_gt = int(np.logical_and(gt_boundary, near_pred).sum())
        pred_boundary_count = int(pred_boundary.sum())
        gt_boundary_count = int(gt_boundary.sum())
        precision = matched_pred / pred_boundary_count if pred_boundary_count else 0.0
        recall = matched_gt / gt_boundary_count if gt_boundary_count else 0.0
        boundary_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        values[category_id] = {
            "intersection": intersection, "union": union,
            "gt_pixels": gt_count, "pred_pixels": pred_count,
            "boundary_matched_pred": matched_pred, "boundary_matched_gt": matched_gt,
            "boundary_pred": pred_boundary_count, "boundary_gt": gt_boundary_count,
        }
        per_image[category_id] = {"iou": iou, "dice": dice, "boundary_f1": boundary_f1}
    if not per_image:
        per_image = {category_id: {"iou": 0.0, "dice": 0.0, "boundary_f1": 0.0}
                     for category_id in category_ids}
    return values, per_image


def merge_semantic_totals(totals, update):
    for category_id, values in update.items():
        for name, value in values.items():
            totals[category_id][name] += value


def finalize_semantic(totals, category_names):
    classes = {}
    for category_id, values in totals.items():
        intersection = values["intersection"]
        union = values["union"]
        gt_pixels = values["gt_pixels"]
        pred_pixels = values["pred_pixels"]
        precision = (values["boundary_matched_pred"] / values["boundary_pred"]
                     if values["boundary_pred"] else 0.0)
        recall = (values["boundary_matched_gt"] / values["boundary_gt"]
                  if values["boundary_gt"] else 0.0)
        classes[str(category_id)] = {
            "name": category_names.get(category_id, str(category_id)),
            "iou": intersection / union if union else None,
            "dice": 2 * intersection / (gt_pixels + pred_pixels) if gt_pixels + pred_pixels else None,
            "boundary_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "gt_pixels": gt_pixels,
            "pred_pixels": pred_pixels,
        }
    valid = [values for values in classes.values() if values["iou"] is not None]
    return {
        "mIoU": float(np.mean([v["iou"] for v in valid])) if valid else None,
        "mean_Dice": float(np.mean([v["dice"] for v in valid])) if valid else None,
        "mean_boundary_F1": float(np.mean([v["boundary_f1"] for v in valid])) if valid else None,
        "per_class": classes,
    }


def coco_metrics(coco_gt, detections, image_ids, category_ids):
    summary = {}
    console = {}
    for task in ("bbox", "segm"):
        if detections:
            coco_dt = coco_gt.loadRes(detections)
        else:
            coco_dt = COCO()
            coco_dt.dataset = {"images": [], "annotations": [], "categories": coco_gt.dataset["categories"]}
            coco_dt.createIndex()
        evaluator = COCOeval(coco_gt, coco_dt, task)
        evaluator.params.imgIds = list(image_ids)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        console[task] = stream.getvalue()
        summary[task] = dict(zip(COCO_STAT_NAMES, [float(v) for v in evaluator.stats]))

        per_class = {}
        for category_id in category_ids:
            class_eval = COCOeval(coco_gt, coco_dt, task)
            class_eval.params.imgIds = list(image_ids)
            class_eval.params.catIds = [int(category_id)]
            with contextlib.redirect_stdout(io.StringIO()):
                class_eval.evaluate()
                class_eval.accumulate()
                class_eval.summarize()
            per_class[str(category_id)] = {
                "AP": float(class_eval.stats[0]),
                "AP50": float(class_eval.stats[1]),
                "AP75": float(class_eval.stats[2]),
            }
        summary[task]["per_class"] = per_class
    return summary, console


@torch.inference_mode()
def evaluate_model(
    model, loader, annotation_file, records, device, category_names,
    score_threshold=0.5, mask_threshold=0.5, boundary_tolerance=2,
    max_dets=100, warmup=2,
):
    model.eval()
    category_ids = sorted(int(k) for k in category_names if int(k) != 0)
    coco_gt, gt_dataset = build_coco_ground_truth(annotation_file, records)
    detections = []
    semantic_totals = defaultdict(lambda: defaultdict(int))
    per_image = []
    latencies = []
    first_image = None

    for batch_index, (images, targets) in enumerate(loader):
        images_device = [image.to(device) for image in images]
        if first_image is None and images_device:
            first_image = images_device[0]
            for _ in range(warmup):
                model([first_image])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        outputs = model(images_device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        outputs = [{key: value.cpu() for key, value in output.items()} for output in outputs]
        latencies.extend([elapsed / len(images)] * len(images))

        for image, target, output in zip(images, targets, outputs):
            image_id = int(target["image_id"].item())
            boxes = output["boxes"].numpy()
            boxes[:, 2:4] -= boxes[:, 0:2]
            scores = output["scores"].numpy()
            labels = output["labels"].numpy()
            masks = output["masks"][:, 0].numpy()
            for index in range(min(len(scores), max_dets)):
                mask = (masks[index] >= mask_threshold).astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask))
                rle["counts"] = rle["counts"].decode("ascii")
                detections.append({
                    "image_id": image_id,
                    "category_id": int(labels[index]),
                    "bbox": [float(v) for v in boxes[index]],
                    "score": float(scores[index]),
                    "segmentation": rle,
                })
            update, image_class_metrics = semantic_update(
                target, output, category_ids, score_threshold, mask_threshold, boundary_tolerance
            )
            merge_semantic_totals(semantic_totals, update)
            image_iou = float(np.mean([v["iou"] for v in image_class_metrics.values()]))
            image_dice = float(np.mean([v["dice"] for v in image_class_metrics.values()]))
            image_bf1 = float(np.mean([v["boundary_f1"] for v in image_class_metrics.values()]))
            per_image.append({
                "image_id": image_id, "mIoU": image_iou, "Dice": image_dice,
                "boundary_F1": image_bf1, "gt_instances": int(target["labels"].numel()),
                "pred_instances": int((scores >= score_threshold).sum()),
                "latency_seconds": latencies[-1],
                "class_metrics": image_class_metrics,
            })
        if (batch_index + 1) % 10 == 0:
            print(f"evaluated batches: {batch_index + 1}/{len(loader)}", flush=True)

    summary, console = coco_metrics(coco_gt, detections, [int(r["id"]) for r in records], category_ids)
    summary["semantic_at_score_threshold"] = {
        "score_threshold": score_threshold,
        "mask_threshold": mask_threshold,
        "boundary_tolerance_pixels": boundary_tolerance,
        **finalize_semantic(semantic_totals, category_names),
    }
    summary["latency"] = {
        "mean_seconds_per_image": float(np.mean(latencies)) if latencies else None,
        "median_seconds_per_image": float(np.median(latencies)) if latencies else None,
        "fps_from_mean": float(1 / np.mean(latencies)) if latencies and np.mean(latencies) > 0 else None,
        "warmup_iterations": warmup,
        "device": str(device),
    }
    return {
        "metrics": summary,
        "per_image": per_image,
        "detections": detections,
        "ground_truth": gt_dataset,
        "coco_console": console,
    }


def json_default(value):
    if isinstance(value, bytes):
        return value.decode("ascii")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_evaluation(result, output_dir: Path, metadata=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata or {}, "metrics": result["metrics"]}
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, default=json_default, indent=2)
    with (output_dir / "predictions_coco.json").open("w", encoding="utf-8") as handle:
        json.dump(result["detections"], handle, ensure_ascii=False, default=json_default)
    with (output_dir / "ground_truth.json").open("w", encoding="utf-8") as handle:
        json.dump(result["ground_truth"], handle, ensure_ascii=False, default=json_default)
    with (output_dir / "coco_summary.txt").open("w", encoding="utf-8") as handle:
        for task, text in result["coco_console"].items():
            handle.write(f"[{task}]\n{text}\n")
    fields = ["image_id", "mIoU", "Dice", "boundary_F1", "gt_instances", "pred_instances", "latency_seconds"]
    with (output_dir / "per_image_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in result["per_image"]:
            writer.writerow({key: row[key] for key in fields})
    with (output_dir / "per_image_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result["per_image"], handle, ensure_ascii=False, default=json_default, indent=2)

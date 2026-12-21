"""Analyze saved V2.1 test predictions without changing model or tuning on test data."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from fashion_v2.dataset import load_json, segmentation_to_mask
from fashion_v2.error_analysis import classify_image_errors, size_group

PRED_TYPES = ["correct", "classification", "duplicate", "localization", "background"]
GT_TYPES = ["correct", "wrong_class", "poor_overlap", "no_prediction"]
PRED_CN = {"correct": "正确匹配", "classification": "分类混淆", "duplicate": "重复检测",
           "localization": "定位/掩码重叠不足", "background": "无有效对应的背景误检"}
GT_CN = {"correct": "正确召回", "wrong_class": "因分类错误未正确召回",
         "poor_overlap": "有同类预测但重叠不足", "no_prediction": "没有有效同类预测"}


def write_csv(path, rows, fieldnames=None):
    if not rows and not fieldnames:
        return
    if fieldnames is None:
        fieldnames = list(rows[0])
        for row in rows[1:]:
            fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def decode_masks(items, height, width):
    if not items:
        return np.zeros((0, height, width), dtype=np.uint8)
    return np.stack([segmentation_to_mask(item["segmentation"], height, width) for item in items])


def main():
    parser = argparse.ArgumentParser(description="Fixed-threshold instance error diagnostics")
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True, help="Full official train JSON")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--overlap-floor", type=float, default=0.1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload = load_json(args.evaluation_dir / "metrics.json")
    metrics = metrics_payload["metrics"]
    gt_dataset = load_json(args.evaluation_dir / "ground_truth.json")
    predictions = load_json(args.evaluation_dir / "predictions_coco.json")
    manifest = load_json(args.manifest)
    source_annotations = load_json(args.annotations)
    categories = sorted(gt_dataset["categories"], key=lambda item: int(item["id"]))
    category_names = {int(item["id"]): item["name"] for item in categories}
    category_ids = sorted(category_names)

    split_image_ids = {
        split: {int(record["id"]) for record in manifest["splits"][split]}
        for split in ("train", "val", "test")
    }
    support = {split: Counter() for split in split_image_ids}
    for annotation in source_annotations["annotations"]:
        image_id = int(annotation["image_id"])
        for split, image_ids in split_image_ids.items():
            if image_id in image_ids:
                support[split][int(annotation["category_id"])] += 1

    gt_by_image = defaultdict(list)
    pred_by_image = defaultdict(list)
    for annotation in gt_dataset["annotations"]:
        gt_by_image[int(annotation["image_id"])].append(annotation)
    for prediction in predictions:
        if float(prediction["score"]) >= args.score_threshold:
            pred_by_image[int(prediction["image_id"])].append(prediction)

    pred_rows, gt_rows, image_rows = [], [], []
    pred_totals, gt_totals = Counter(), Counter()
    size_totals = defaultdict(Counter)
    per_class = {category_id: {"pred": Counter(), "gt": Counter()} for category_id in category_ids}
    confusion = np.zeros((len(category_ids), len(category_ids)), dtype=np.int64)
    confusion_pairs = Counter()

    for image_index, image in enumerate(sorted(gt_dataset["images"], key=lambda item: int(item["id"]))):
        image_id = int(image["id"])
        height, width = int(image["height"]), int(image["width"])
        gts = gt_by_image[image_id]
        preds = pred_by_image[image_id]
        gt_masks = decode_masks(gts, height, width)
        pred_masks = decode_masks(preds, height, width)
        result = classify_image_errors(
            [int(item["category_id"]) for item in gts], gt_masks,
            [int(item["category_id"]) for item in preds],
            [float(item["score"]) for item in preds], pred_masks,
            score_threshold=args.score_threshold, iou_threshold=args.iou_threshold,
            overlap_floor=args.overlap_floor,
        )
        pred_status = result["pred_status"]
        gt_status = result["gt_status"]
        pred_match = result["pred_match"]
        gt_match = result["gt_match"]
        ious = result["ious"]
        pred_totals.update(pred_status)
        gt_totals.update(gt_status)
        image_counter = Counter(pred_status)
        image_counter.update({f"gt_{key}": value for key, value in Counter(gt_status).items()})

        for pred_index, (prediction, status) in enumerate(zip(preds, pred_status)):
            category_id = int(prediction["category_id"])
            match = int(pred_match[pred_index])
            per_class[category_id]["pred"][status] += 1
            matched_gt_id = int(gts[match]["id"]) if match >= 0 else None
            matched_gt_category = int(gts[match]["category_id"]) if match >= 0 else None
            same_class = [index for index, gt in enumerate(gts)
                          if int(gt["category_id"]) == category_id]
            max_same = float(ious[pred_index, same_class].max()) if same_class else 0.0
            pred_rows.append({
                "image_id": image_id, "file_name": image["file_name"],
                "prediction_index": pred_index, "predicted_category_id": category_id,
                "predicted_category": category_names[category_id],
                "score": float(prediction["score"]), "status": status,
                "matched_gt_id": matched_gt_id, "matched_gt_category_id": matched_gt_category,
                "matched_gt_category": category_names.get(matched_gt_category),
                "matched_mask_iou": float(ious[pred_index, match]) if match >= 0 else None,
                "max_same_class_mask_iou": max_same,
                "mask_area": int(pred_masks[pred_index].sum()),
            })
            if status in {"correct", "classification"} and match >= 0:
                gt_category = int(gts[match]["category_id"])
                confusion[category_ids.index(gt_category), category_ids.index(category_id)] += 1
                if status == "classification":
                    confusion_pairs[(gt_category, category_id)] += 1

        for gt_index, (annotation, status) in enumerate(zip(gts, gt_status)):
            category_id = int(annotation["category_id"])
            match = int(gt_match[gt_index])
            per_class[category_id]["gt"][status] += 1
            area = int(gt_masks[gt_index].sum())
            group = size_group(area)
            size_totals[group][status] += 1
            matched_pred_category = int(preds[match]["category_id"]) if match >= 0 else None
            gt_rows.append({
                "image_id": image_id, "file_name": image["file_name"],
                "gt_annotation_id": int(annotation["id"]), "gt_index": gt_index,
                "gt_category_id": category_id, "gt_category": category_names[category_id],
                "status": status, "matched_prediction_index": match if match >= 0 else None,
                "matched_pred_category_id": matched_pred_category,
                "matched_pred_category": category_names.get(matched_pred_category),
                "matched_mask_iou": float(ious[match, gt_index]) if match >= 0 else None,
                "mask_area": area, "coco_size_group": group,
            })
        image_rows.append({"image_id": image_id, "file_name": image["file_name"],
                           "gt_instances": len(gts), "pred_instances": len(preds), **image_counter})
        if (image_index + 1) % 50 == 0:
            print(f"analyzed {image_index + 1}/{len(gt_dataset['images'])} images", flush=True)

    class_rows = []
    for category_id in category_ids:
        values = per_class[category_id]
        gt_count = sum(values["gt"].values())
        pred_count = sum(values["pred"].values())
        ap = metrics["segm"]["per_class"][str(category_id)]["AP"]
        class_rows.append({
            "category_id": category_id, "category": category_names[category_id],
            "train_instances": support["train"][category_id],
            "val_instances": support["val"][category_id],
            "test_instances": support["test"][category_id],
            "mask_AP": ap,
            "mask_AP50": metrics["segm"]["per_class"][str(category_id)]["AP50"],
            "mask_AP75": metrics["segm"]["per_class"][str(category_id)]["AP75"],
            "fixed_threshold_gt_recall": values["gt"]["correct"] / gt_count if gt_count else None,
            "fixed_threshold_pred_precision": values["pred"]["correct"] / pred_count if pred_count else None,
            **{f"pred_{name}": values["pred"][name] for name in PRED_TYPES},
            **{f"gt_{name}": values["gt"][name] for name in GT_TYPES},
        })

    size_rows = []
    for group in ("small", "medium", "large"):
        counts = size_totals[group]
        total = sum(counts.values())
        size_rows.append({
            "size_group": group, "gt_instances": total,
            "coco_mask_AP": metrics["segm"][f"AP_{group}"],
            "coco_mask_AR100": metrics["segm"][f"AR_{group}"],
            "fixed_threshold_correct": counts["correct"],
            "fixed_threshold_recall": counts["correct"] / total if total else None,
            **{f"gt_{name}": counts[name] for name in GT_TYPES},
        })

    valid_classes = [row for row in class_rows if row["train_instances"] > 0 and row["mask_AP"] >= 0]
    log_support = np.log1p([row["train_instances"] for row in valid_classes])
    aps = np.array([row["mask_AP"] for row in valid_classes])
    correlation = {
        "classes": len(valid_classes),
        "spearman_train_support_vs_mask_AP": float(stats.spearmanr(log_support, aps).statistic),
        "pearson_log_train_support_vs_mask_AP": float(stats.pearsonr(log_support, aps).statistic),
        "note": "Thirteen-class exploratory correlation only; not causal evidence.",
    }
    total_gt = sum(gt_totals.values())
    total_pred = sum(pred_totals.values())
    summary = {
        "protocol": {
            "score_threshold": args.score_threshold, "mask_iou_threshold": args.iou_threshold,
            "overlap_floor": args.overlap_floor,
            "description": "Heuristic fixed-threshold diagnostics; not a decomposition of COCO AP.",
            "matching": "Class-aware score-ordered correct matches, duplicates, residual cross-class confusion, then residual overlap.",
        },
        "evaluation_checkpoint_epoch": metrics_payload["metadata"].get("checkpoint_epoch"),
        "images": len(gt_dataset["images"]), "gt_instances": total_gt, "pred_instances": total_pred,
        "prediction_status": dict(pred_totals), "ground_truth_status": dict(gt_totals),
        "fixed_threshold_instance_recall": gt_totals["correct"] / total_gt if total_gt else None,
        "fixed_threshold_prediction_precision": pred_totals["correct"] / total_pred if total_pred else None,
        "official_coco_mask_metrics": {key: metrics["segm"][key] for key in
                                       ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")},
        "support_correlation": correlation,
    }

    write_csv(args.output_dir / "prediction_errors.csv", pred_rows)
    write_csv(args.output_dir / "ground_truth_outcomes.csv", gt_rows)
    write_csv(args.output_dir / "per_image_errors.csv", image_rows)
    write_csv(args.output_dir / "per_class_error_analysis.csv", class_rows)
    write_csv(args.output_dir / "size_analysis.csv", size_rows)
    pair_rows = [{"gt_category_id": gt, "gt_category": category_names[gt],
                  "pred_category_id": pred, "pred_category": category_names[pred], "count": count}
                 for (gt, pred), count in confusion_pairs.most_common()]
    write_csv(args.output_dir / "classification_confusion_pairs.csv", pair_rows,
              ["gt_category_id", "gt_category", "pred_category_id", "pred_category", "count"])
    matrix_rows = []
    for gt in category_ids:
        matrix_rows.append({"gt_category": category_names[gt],
                            **{category_names[pred]: int(confusion[category_ids.index(gt), category_ids.index(pred)])
                               for pred in category_ids}})
    write_csv(args.output_dir / "matched_class_confusion_matrix.csv", matrix_rows)
    with (args.output_dir / "error_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    names = [category_names[category_id] for category_id in category_ids]
    fig, axis = plt.subplots(figsize=(13, 5.5))
    bottom = np.zeros(len(category_ids))
    for status in PRED_TYPES[1:]:
        values = np.array([per_class[category_id]["pred"][status] for category_id in category_ids])
        axis.bar(names, values, bottom=bottom, label=status)
        bottom += values
    axis.set_ylabel("Prediction count at score >= 0.5")
    axis.set_title("Fixed-threshold prediction error types by predicted class")
    axis.tick_params(axis="x", rotation=40)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "errors_by_class.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    groups = [row["size_group"] for row in size_rows]
    axes[0].bar(groups, [row["coco_mask_AP"] for row in size_rows], color="#287d8e")
    axes[0].set(title="Official COCO mask AP by instance size", ylim=(0, 1), ylabel="AP")
    axes[1].bar(groups, [row["fixed_threshold_recall"] for row in size_rows], color="#d1495b")
    axes[1].set(title="Fixed-threshold correct recall", ylim=(0, 1), ylabel="Recall")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_dir / "size_analysis.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5.5))
    axis.scatter([row["train_instances"] for row in valid_classes],
                 [row["mask_AP"] for row in valid_classes], s=55, color="#287d8e")
    for row in valid_classes:
        axis.annotate(row["category"], (row["train_instances"], row["mask_AP"]), fontsize=8,
                      xytext=(4, 4), textcoords="offset points")
    axis.set(xscale="log", xlabel="Training instances (log scale)", ylabel="Test mask AP",
             title="Class support versus test performance", ylim=(0, 1))
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_dir / "class_support_vs_mask_ap.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.set(xlabel="Predicted class", ylabel="Ground-truth class",
             title="One-to-one matched classes at mask IoU >= 0.5")
    for row in range(len(names)):
        for column in range(len(names)):
            value = confusion[row, column]
            if value:
                axis.text(column, row, str(value), ha="center", va="center", fontsize=7,
                          color="white" if value > confusion.max() * 0.55 else "black")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(args.output_dir / "matched_class_confusion_matrix.png", dpi=180)
    plt.close(fig)

    dominant_pred = max((name for name in PRED_TYPES if name != "correct"),
                        key=lambda name: pred_totals[name])
    dominant_gt = max((name for name in GT_TYPES if name != "correct"),
                      key=lambda name: gt_totals[name])
    top_pairs = "；".join(f"{row['gt_category']}→{row['pred_category']} {row['count']}次"
                         for row in pair_rows[:5]) or "无"
    size_text = "\n".join(
        f"| {row['size_group']} | {row['gt_instances']} | {row['coco_mask_AP']:.6f} | "
        f"{row['fixed_threshold_recall']:.4f} |" for row in size_rows)
    weakest = sorted(valid_classes, key=lambda row: row["mask_AP"])[:5]
    weakest_text = "；".join(f"{row['category']} AP={row['mask_AP']:.4f}（训练{row['train_instances']}个）"
                            for row in weakest)
    report = f"""# V2.2 测试集错误分析报告

## 分析口径

本报告使用 V2.1 最佳权重在独立测试集上已经保存的预测与真值，没有重新调参。正式性能仍为 COCO mask AP={metrics['segm']['AP']:.6f}。以下错误数量采用置信度≥{args.score_threshold:.2f}、掩码IoU≥{args.iou_threshold:.2f}的固定阈值启发式匹配，用于解释错误类型，**不是COCO AP的数学分解，也不能把各错误数直接换算为AP**。

## 总体结果

测试集共 {len(gt_dataset['images'])} 张图片、{total_gt} 个真值实例；阈值以上共有 {total_pred} 个预测。固定阈值下正确匹配 {gt_totals['correct']} 个，实例召回率为 {gt_totals['correct'] / total_gt:.4f}，预测精确率为 {pred_totals['correct'] / total_pred:.4f}。

预测侧最多的是“{PRED_CN[dominant_pred]}”（{pred_totals[dominant_pred]}个）；真值未正确召回中最多的是“{GT_CN[dominant_gt]}”（{gt_totals[dominant_gt]}个）。

| 预测类型 | 数量 |
|---|---:|
""" + "\n".join(f"| {PRED_CN[name]} | {pred_totals[name]} |" for name in PRED_TYPES) + f"""

| 真值结果 | 数量 |
|---|---:|
""" + "\n".join(f"| {GT_CN[name]} | {gt_totals[name]} |" for name in GT_TYPES) + f"""

## 实例尺寸

尺寸使用COCO定义，面积为原图掩码像素数：small < 32²，medium 为32²～96²，large ≥ 96²。

| 尺寸 | 真值实例数 | 正式mask AP | 固定阈值召回率 |
|---|---:|---:|---:|
{size_text}

## 类别与混淆

固定阈值下数量最多的跨类混淆为：{top_pairs}。完整逐图对应关系见 prediction_errors.csv 和 ground_truth_outcomes.csv。

当前mask AP最低的五类为：{weakest_text}。训练实例数与测试mask AP的Spearman相关系数为 {correlation['spearman_train_support_vs_mask_AP']:.4f}，对数训练实例数与AP的Pearson相关系数为 {correlation['pearson_log_train_support_vs_mask_AP']:.4f}。这里只有13个类别，相关关系仅用于探索，不能据此断言增加样本必然造成特定幅度的提升。

## 使用边界

错误归类依赖固定阈值，主要用于发现主要失败模式和选择后续优化方向。模型选择仍只依据验证集；本报告不使用测试集调整阈值或模型。所有原始逐实例结果、分类别统计、尺寸统计及图表均随本报告保存，可重复生成。
"""
    (args.output_dir / "错误分析报告.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

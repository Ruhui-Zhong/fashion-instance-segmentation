"""Deterministic, fixed-threshold error analysis for instance segmentation.

This is an explanatory diagnostic, not a replacement for COCO AP. Correct and duplicate
matches use class-aware score-ordered matching; residual cross-class matches diagnose
classification confusion. Remaining overlaps distinguish poor localization from background.
"""
from __future__ import annotations

import numpy as np


def mask_iou_matrix(pred_masks: np.ndarray, gt_masks: np.ndarray) -> np.ndarray:
    pred_masks = np.asarray(pred_masks, dtype=bool)
    gt_masks = np.asarray(gt_masks, dtype=bool)
    if pred_masks.ndim != 3 or gt_masks.ndim != 3:
        raise ValueError("Expected prediction and ground-truth masks with shape [N,H,W]")
    if pred_masks.shape[-2:] != gt_masks.shape[-2:]:
        raise ValueError("Prediction and ground-truth mask dimensions differ")
    result = np.zeros((len(pred_masks), len(gt_masks)), dtype=np.float64)
    for pred_index, pred_mask in enumerate(pred_masks):
        pred_area = int(pred_mask.sum())
        if pred_area == 0:
            continue
        for gt_index, gt_mask in enumerate(gt_masks):
            intersection = int(np.logical_and(pred_mask, gt_mask).sum())
            union = pred_area + int(gt_mask.sum()) - intersection
            if union:
                result[pred_index, gt_index] = intersection / union
    return result


def size_group(area: float) -> str:
    """COCO area ranges in original-image pixels."""
    if area < 32 ** 2:
        return "small"
    if area < 96 ** 2:
        return "medium"
    return "large"


def classify_image_errors(
    gt_labels,
    gt_masks,
    pred_labels,
    pred_scores,
    pred_masks,
    score_threshold=0.5,
    iou_threshold=0.5,
    overlap_floor=0.1,
):
    gt_labels = np.asarray(gt_labels, dtype=np.int64)
    pred_labels = np.asarray(pred_labels, dtype=np.int64)
    pred_scores = np.asarray(pred_scores, dtype=np.float64)
    keep = pred_scores >= score_threshold
    original_pred_indices = np.flatnonzero(keep)
    pred_labels = pred_labels[keep]
    pred_scores = pred_scores[keep]
    pred_masks = np.asarray(pred_masks)[keep]
    gt_masks = np.asarray(gt_masks)
    ious = mask_iou_matrix(pred_masks, gt_masks)

    pred_status = np.array(["unassigned"] * len(pred_labels), dtype=object)
    gt_status = np.array(["unassigned"] * len(gt_labels), dtype=object)
    pred_match = np.full(len(pred_labels), -1, dtype=np.int64)
    gt_match = np.full(len(gt_labels), -1, dtype=np.int64)

    # Same-class, score-ordered one-to-one matching, mirroring the fixed-IoU diagnostic.
    for pred_index in np.argsort(-pred_scores, kind="stable"):
        candidates = [
            gt_index for gt_index in range(len(gt_labels))
            if gt_status[gt_index] == "unassigned"
            and gt_labels[gt_index] == pred_labels[pred_index]
            and ious[pred_index, gt_index] >= iou_threshold
        ]
        if candidates:
            gt_index = max(candidates, key=lambda index: ious[pred_index, index])
            pred_status[pred_index] = "correct"
            gt_status[gt_index] = "correct"
            pred_match[pred_index] = gt_index
            gt_match[gt_index] = pred_index

    # Additional same-class detections overlapping an already matched GT are duplicates.
    for pred_index in np.argsort(-pred_scores, kind="stable"):
        if pred_status[pred_index] != "unassigned":
            continue
        duplicates = [
            gt_index for gt_index in range(len(gt_labels))
            if gt_status[gt_index] == "correct" and gt_labels[gt_index] == pred_labels[pred_index]
            and ious[pred_index, gt_index] >= iou_threshold
        ]
        if duplicates:
            gt_index = max(duplicates, key=lambda index: ious[pred_index, index])
            pred_status[pred_index] = "duplicate"
            pred_match[pred_index] = gt_index

    # Match residual detections across classes only to diagnose label confusion.
    pairs = [
        (float(ious[pred_index, gt_index]), float(pred_scores[pred_index]), pred_index, gt_index)
        for pred_index in range(len(pred_labels)) for gt_index in range(len(gt_labels))
        if pred_status[pred_index] == "unassigned" and gt_status[gt_index] == "unassigned"
        and pred_labels[pred_index] != gt_labels[gt_index]
        and ious[pred_index, gt_index] >= iou_threshold
    ]
    for _, _, pred_index, gt_index in sorted(pairs, reverse=True):
        if pred_status[pred_index] != "unassigned" or gt_status[gt_index] != "unassigned":
            continue
        pred_status[pred_index] = "classification"
        gt_status[gt_index] = "wrong_class"
        pred_match[pred_index] = gt_index
        gt_match[gt_index] = pred_index

    # Residual same-class overlap below the match threshold is poor localization/mask quality.
    for pred_index in range(len(pred_labels)):
        if pred_status[pred_index] != "unassigned":
            continue
        same_class = np.flatnonzero(gt_labels == pred_labels[pred_index])
        if len(same_class) and float(ious[pred_index, same_class].max()) >= overlap_floor:
            pred_status[pred_index] = "localization"
            gt_index = int(same_class[np.argmax(ious[pred_index, same_class])])
            pred_match[pred_index] = gt_index
        else:
            pred_status[pred_index] = "background"

    for gt_index in range(len(gt_labels)):
        if gt_status[gt_index] != "unassigned":
            continue
        same_class = np.flatnonzero(pred_labels == gt_labels[gt_index])
        if len(same_class) and float(ious[same_class, gt_index].max()) >= overlap_floor:
            gt_status[gt_index] = "poor_overlap"
            gt_match[gt_index] = int(same_class[np.argmax(ious[same_class, gt_index])])
        else:
            gt_status[gt_index] = "no_prediction"

    return {
        "pred_status": pred_status.tolist(),
        "gt_status": gt_status.tolist(),
        "pred_match": pred_match.tolist(),
        "gt_match": gt_match.tolist(),
        "ious": ious,
        "original_pred_indices": original_pred_indices,
        "filtered_pred_labels": pred_labels,
        "filtered_pred_scores": pred_scores,
    }

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .constants import COLORS


def tensor_to_pil(image):
    array = (image.detach().cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def get_font(size=13):
    candidates = [
        "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def render_instances(image, output, category_names, score_threshold=0.5, mask_threshold=0.5, ground_truth=False):
    canvas = tensor_to_pil(image).convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    boxes = output["boxes"].detach().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    masks = output["masks"].detach().cpu().numpy()
    scores = (np.ones(len(labels)) if ground_truth else output["scores"].detach().cpu().numpy())
    for index in range(len(labels)):
        if scores[index] < score_threshold:
            continue
        category_id = int(labels[index])
        color = COLORS[(category_id - 1) % len(COLORS)]
        mask = masks[index]
        if mask.ndim == 3:
            mask = mask[0]
        mask = mask >= mask_threshold
        if not mask.any():
            continue
        layer = np.zeros((*mask.shape, 4), dtype=np.uint8)
        layer[mask] = [*color, 95]
        overlay = Image.alpha_composite(overlay, Image.fromarray(layer, mode="RGBA"))
    canvas = Image.alpha_composite(canvas, overlay)
    draw = ImageDraw.Draw(canvas)
    font = get_font()
    for index in range(len(labels)):
        if scores[index] < score_threshold:
            continue
        category_id = int(labels[index])
        color = COLORS[(category_id - 1) % len(COLORS)]
        x1, y1, x2, y2 = [float(v) for v in boxes[index]]
        draw.rectangle((x1, y1, x2, y2), outline=(*color, 255), width=2)
        name = category_names.get(category_id, str(category_id))
        text = name if ground_truth else f"{name} {scores[index]:.3f}"
        text_box = draw.textbbox((x1, y1), text, font=font)
        text_width, text_height = text_box[2] - text_box[0], text_box[3] - text_box[1]
        top = max(0, y1 - text_height - 5)
        draw.rectangle((x1, top, x1 + text_width + 5, top + text_height + 5), fill=(*color, 225))
        draw.text((x1 + 2, top + 1), text, fill=(255, 255, 255, 255), font=font)
    return canvas.convert("RGB")


def save_comparison(image, target, output, path, category_names, score_threshold=0.5, mask_threshold=0.5):
    left = render_instances(image, target, category_names, ground_truth=True)
    right = render_instances(image, output, category_names, score_threshold, mask_threshold)
    band = 30
    comparison = Image.new("RGB", (left.width + right.width, max(left.height, right.height) + band), "white")
    comparison.paste(left, (0, band))
    comparison.paste(right, (left.width, band))
    draw = ImageDraw.Draw(comparison)
    font = get_font(15)
    draw.text((8, 6), "Ground truth", fill="black", font=font)
    draw.text((left.width + 8, 6), "Mask R-CNN prediction", fill="black", font=font)
    comparison.save(path)


def save_prediction_visual(image, output, path, category_names, score_threshold=0.5, mask_threshold=0.5):
    render_instances(image, output, category_names, score_threshold, mask_threshold).save(path)

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset

from .constants import MODANET_CATEGORIES
from .transforms import get_transform


def segmentation_to_mask(segmentation, height: int, width: int) -> np.ndarray:
    """Decode polygon/RLE without resizing masks or mutating source annotations."""
    segmentation = copy.deepcopy(segmentation)
    if isinstance(segmentation, list):
        polygons = [p for p in segmentation if len(p) >= 6]
        if not polygons:
            return np.zeros((height, width), dtype=np.uint8)
        rles = mask_utils.frPyObjects(polygons, height, width)
        rle = mask_utils.merge(rles)
    elif isinstance(segmentation, dict):
        counts = segmentation.get("counts")
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(segmentation, height, width)
        else:
            rle = segmentation
    else:
        raise ValueError(f"Unsupported segmentation type: {type(segmentation)!r}")
    decoded = mask_utils.decode(rle)
    if decoded.ndim == 3:
        decoded = np.any(decoded, axis=2)
    return decoded.astype(np.uint8)


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


class ModaNetDataset(Dataset):
    def __init__(
        self,
        images_dir: str | Path,
        annotation_file: str | Path,
        manifest_file: str | Path,
        split: str,
        train: bool = False,
        photometric: bool = False,
    ):
        self.images_dir = Path(images_dir)
        self.annotation_file = Path(annotation_file)
        self.manifest_file = Path(manifest_file)
        self.split = split
        self.transforms = get_transform(train, photometric=photometric)
        manifest = load_json(manifest_file)
        if split not in manifest["splits"]:
            raise KeyError(f"Split {split!r} is absent from {manifest_file}")
        self.records = list(manifest["splits"][split])
        self.image_ids = [int(record["id"]) for record in self.records]
        if len(self.image_ids) != len(set(self.image_ids)):
            raise ValueError(f"Duplicate image IDs in split {split}")

        coco = load_json(annotation_file)
        annotations_by_image = {image_id: [] for image_id in self.image_ids}
        for annotation in coco["annotations"]:
            image_id = int(annotation["image_id"])
            if image_id in annotations_by_image:
                annotations_by_image[image_id].append(annotation)
        self.annotations_by_image = annotations_by_image
        self.categories = manifest.get("categories", MODANET_CATEGORIES)
        self.category_names = {int(c["id"]): c["name"] for c in self.categories}
        if not self.records:
            raise ValueError(f"Split {split} contains no images")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image_id = int(record["id"])
        image_path = self.images_dir / record["file_name"]
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if [width, height] != [int(record["width"]), int(record["height"])]:
            raise ValueError(f"Image dimensions changed after preparation: {image_path}")

        masks, boxes, labels, areas, crowds = [], [], [], [], []
        for annotation in self.annotations_by_image[image_id]:
            mask = segmentation_to_mask(annotation["segmentation"], height, width)
            area = float(mask.sum())
            if area <= 0:
                continue
            # Recompute XYWH from the polygon mask; some legacy ModaNet boxes are noisy.
            x, y, box_width, box_height = [float(v) for v in mask_utils.toBbox(
                mask_utils.encode(np.asfortranarray(mask))
            )]
            if box_width <= 1 or box_height <= 1:
                continue
            masks.append(mask)
            boxes.append([x, y, x + box_width, y + box_height])
            labels.append(int(annotation["category_id"]))
            areas.append(area)
            crowds.append(int(annotation.get("iscrowd", 0)))

        if masks:
            masks_array = np.stack(masks).astype(np.uint8)
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
            area_tensor = torch.as_tensor(areas, dtype=torch.float32)
            crowd_tensor = torch.as_tensor(crowds, dtype=torch.int64)
        else:
            masks_array = np.zeros((0, height, width), dtype=np.uint8)
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area_tensor = torch.zeros((0,), dtype=torch.float32)
            crowd_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "masks": torch.from_numpy(masks_array),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": area_tensor,
            "iscrowd": crowd_tensor,
        }
        image, target = self.transforms(image, target)
        return image, target

    def record_for_id(self, image_id: int):
        return next(record for record in self.records if int(record["id"]) == int(image_id))


def collate_fn(batch):
    return tuple(zip(*batch))

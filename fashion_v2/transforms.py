from __future__ import annotations

import random
from typing import Any

import torch
from torchvision.transforms import functional as F


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image: torch.Tensor, target: dict[str, Any]):
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target


class RandomHorizontalFlip:
    """Flip image, boxes and every instance mask with the same probability."""

    def __init__(self, probability: float = 0.5):
        self.probability = probability

    def __call__(self, image: torch.Tensor, target: dict[str, Any]):
        if random.random() >= self.probability:
            return image, target
        _, _, width = image.shape
        image = torch.flip(image, dims=[-1])
        if target["boxes"].numel() > 0:
            boxes = target["boxes"].clone()
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            target["boxes"] = boxes
            target["masks"] = torch.flip(target["masks"], dims=[-1])
        return image, target


class RandomPhotometric:
    """Apply mild color jitter to the image without changing boxes or masks."""

    def __init__(self, probability: float = 0.8, jitter: float = 0.15):
        self.probability = probability
        self.jitter = jitter

    def __call__(self, image: torch.Tensor, target: dict[str, Any]):
        if random.random() >= self.probability:
            return image, target
        image = F.adjust_brightness(image, random.uniform(1 - self.jitter, 1 + self.jitter))
        image = F.adjust_contrast(image, random.uniform(1 - self.jitter, 1 + self.jitter))
        image = F.adjust_saturation(image, random.uniform(1 - self.jitter, 1 + self.jitter))
        return image.clamp(0.0, 1.0), target


class ToTensor:
    def __call__(self, image, target):
        return F.to_tensor(image), target


def get_transform(train: bool, photometric: bool = False):
    transforms = [ToTensor()]
    if train:
        transforms.append(RandomHorizontalFlip(0.5))
        if photometric:
            transforms.append(RandomPhotometric(probability=0.8, jitter=0.15))
    return Compose(transforms)

from __future__ import annotations

import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from .constants import NUM_CLASSES


def build_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    min_size: int = 512,
    max_size: int = 768,
    freeze: str = "partial",
    trainable_backbone_layers: int | None = None,
):
    """Build Mask R-CNN with new 13-class detection and instance-mask heads."""
    weights = "COCO_V1" if pretrained else None
    backbone_weights = "IMAGENET1K_V1" if pretrained else None
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=backbone_weights,
        num_classes=91 if pretrained else num_classes,
        min_size=min_size,
        max_size=max_size,
    )
    if pretrained:
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_features_mask, 256, num_classes
        )
    configure_trainable(model, freeze)
    return model


def configure_trainable(model, strategy: str):
    if strategy not in {"heads", "partial", "full"}:
        raise ValueError("freeze must be one of: heads, partial, full")

    for parameter in model.parameters():
        parameter.requires_grad = True

    if strategy == "heads":
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
    elif strategy == "partial":
        # Keep low-level ImageNet/COCO features fixed; adapt high-level semantics.
        for name, parameter in model.backbone.body.named_parameters():
            if name.startswith(("conv1", "bn1", "layer1", "layer2")):
                parameter.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    model.trainable_parameter_count = trainable
    model.total_parameter_count = total
    return model


def move_targets(targets, device):
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def load_checkpoint(path: str, device, **model_overrides):
    """Load a project checkpoint. Only open checkpoints produced by this project."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    args = checkpoint.get("args", {})
    settings = {
        "num_classes": len(checkpoint.get("categories", [])) + 1 or NUM_CLASSES,
        "pretrained": False,
        "min_size": args.get("min_size", 512),
        "max_size": args.get("max_size", 768),
        "freeze": "full",
    }
    settings.update(model_overrides)
    model = build_model(**settings)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    return model, checkpoint


def optimizer_for(model, learning_rate: float, weight_decay: float):
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise RuntimeError("No trainable parameters remain after freezing.")
    return torch.optim.SGD(
        parameters, lr=learning_rate, momentum=0.9, weight_decay=weight_decay
    )

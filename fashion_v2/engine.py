import math
import time
from collections import defaultdict

import torch

from .model import move_targets


def train_one_epoch(model, loader, optimizer, device, scaler=None, accumulation_steps: int = 1):
    model.train()
    totals = defaultdict(float)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    valid_steps = 0

    for step, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device) for image in images]
        targets = move_targets(targets, device)
        if any(target["labels"].numel() == 0 for target in targets):
            raise ValueError("Training batch contains an empty target; check prepared annotations")

        with torch.autocast(device_type=device.type, enabled=(scaler is not None)):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            scaled_loss = losses / accumulation_steps
        if not torch.isfinite(losses):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss_dict}")

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if step % accumulation_steps == 0 or step == len(loader):
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=10.0
            )
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        valid_steps += 1
        for name, value in loss_dict.items():
            totals[name] += float(value.detach().cpu())
        totals["loss"] += float(losses.detach().cpu())

    metrics = {name: value / max(valid_steps, 1) for name, value in totals.items()}
    metrics["seconds"] = time.perf_counter() - started
    if device.type == "cuda":
        metrics["max_gpu_memory_mib"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return metrics


@torch.inference_mode()
def validation_loss(model, loader, device):
    """Torchvision detection losses require train mode; gradients remain disabled."""
    was_training = model.training
    model.train()
    total, count = 0.0, 0
    for images, targets in loader:
        images = [image.to(device) for image in images]
        targets = move_targets(targets, device)
        loss_dict = model(images, targets)
        total += float(sum(loss for loss in loss_dict.values()).cpu())
        count += 1
    if not was_training:
        model.eval()
    return total / max(count, 1)

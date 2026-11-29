import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


def build_model(channels):
    return nn.ModuleDict({
        "detail": block(1, 12),
        "middle": block(12, 24),
        "bottom": block(24, 48),
        "up_middle": block(48 + 24, 24),
        "up_detail": block(24 + 12, 12),
        "masks": nn.Conv2d(12, channels, 1),
    })


def segment(model, image):
    detail = model["detail"](image)
    middle = model["middle"](F.max_pool2d(detail, 2))
    bottom = model["bottom"](F.max_pool2d(middle, 2))
    up = F.interpolate(bottom, scale_factor=2, mode="nearest")
    up = model["up_middle"](torch.cat([up, middle], dim=1))
    up = F.interpolate(up, scale_factor=2, mode="nearest")
    up = model["up_detail"](torch.cat([up, detail], dim=1))
    return model["masks"](up)


def as_tensor(values, device, image):
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    tensor = tensor.contiguous(memory_format=torch.channels_last)
    return tensor / 255 if image else tensor


def mask_loss(logits, target):
    probabilities = logits.sigmoid()
    axes = (0, 2, 3)
    intersection = (probabilities * target).sum(axes)
    overlap = (2 * intersection + 1) / (probabilities.sum(axes) + target.sum(axes) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - overlap.mean()

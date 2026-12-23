"""Random changes for training images. They run on the GPU, one whole batch at a time."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def move_and_rotate(images: torch.Tensor, pads: torch.Tensor, degrees: torch.Tensor,
                    zoom: torch.Tensor, shift: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Rotate, zoom, shift and mirror square images shaped (N, 1, S, S). New corners get the pad value.

    One zoom value is used for both directions, so a hand never becomes wider or longer.
    """
    angle = degrees * math.pi / 180
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    mirror = torch.where(flip, -1.0, 1.0)
    matrix = torch.stack([
        torch.stack([cos * mirror, -sin, shift[:, 0]], dim=1),
        torch.stack([sin * mirror, cos, shift[:, 1]], dim=1),
    ], dim=1)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    fill = pads.view(-1, 1, 1, 1)
    return F.grid_sample(images - fill, grid, padding_mode="zeros", align_corners=False) + fill


def augment(images: torch.Tensor, pads: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Small random changes a real X-ray could show. Images are floats from 0 to 1."""
    n, device = len(images), images.device

    def uniform(low, high, *shape):
        return torch.rand(n, *shape, device=device, generator=generator) * (high - low) + low

    out = move_and_rotate(images, pads, degrees=uniform(-15, 15), zoom=uniform(0.9, 1.1),
                          shift=uniform(-0.1, 0.1, 2), flip=uniform(0, 1) < 0.5)
    contrast, brightness = uniform(0.85, 1.15, 1, 1, 1), uniform(-0.08, 0.08, 1, 1, 1)
    return ((out - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)


def to_model_input(images: torch.Tensor) -> torch.Tensor:
    """Copy one gray channel to three and scale it the way the pretrained ResNet expects."""
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images.expand(-1, 3, -1, -1) - mean) / std

"""Fit an image into a fixed size. Training and inference use this one function."""

from __future__ import annotations

import numpy as np

from visionarch.shared.ops.image import resize_bilinear
from visionarch.shared.types import Array

PAD = 114


def letterbox(image: Array, height: int, width: int) -> tuple[Array, float]:
    """Scale to fit, content at the top left, rest grey. Model pixels / scale = image pixels."""
    scale = min(height / image.shape[0], width / image.shape[1])
    new_height = max(1, round(image.shape[0] * scale))
    new_width = max(1, round(image.shape[1] * scale))
    canvas = np.full((height, width, 3), PAD, np.uint8)
    canvas[:new_height, :new_width] = resize_bilinear(image, (new_width, new_height))
    return canvas, scale

"""Letterbox resizing plus the exact geometry to map outputs back (ARCHITECTURE §3, warning 1).

Pure numpy (DP-7). Different model families expect different letterboxing: centred padding (the
default) or top-left aligned content (YOLOX), nearest-neighbour or bilinear resampling.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ContractViolation
from visionarch.shared.core.model import ImageTransform
from visionarch.shared.ops.image import resize_bilinear, resize_nearest

Align = Literal["center", "top_left"]
Interpolation = Literal["nearest", "bilinear"]


def letterbox(
    pixels: NDArray[np.uint8],
    size: tuple[int, int],
    *,
    pad_value: int = 114,
    align: Align = "center",
    interpolation: Interpolation = "nearest",
) -> tuple[NDArray[np.uint8], ImageTransform]:
    """Fit ``pixels`` (``H x W x C``) into ``size`` = ``(width, height)``, keeping the aspect ratio.

    Returns:
        The padded image and the :class:`ImageTransform` that maps model coordinates back to
        ``pixels``.
    """
    out_w, out_h = size
    if out_w < 1 or out_h < 1:
        raise ContractViolation(f"letterbox size must be positive, got {size}")
    in_h, in_w = pixels.shape[:2]
    scale = min(out_w / in_w, out_h / in_h)
    new_w, new_h = max(1, round(in_w * scale)), max(1, round(in_h * scale))
    resize = resize_bilinear if interpolation == "bilinear" else resize_nearest
    resized = resize(pixels, (new_w, new_h))
    if align == "top_left":
        pad_x, pad_y = 0, 0
    else:
        pad_x, pad_y = (out_w - new_w) // 2, (out_h - new_h) // 2
    canvas = np.full((out_h, out_w, *pixels.shape[2:]), pad_value, np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    transform = ImageTransform(
        scale_x=new_w / in_w, scale_y=new_h / in_h, pad_x=float(pad_x), pad_y=float(pad_y)
    )
    return canvas, transform


def to_nchw_float(
    images: Sequence[NDArray[np.uint8]], *, scale: float = 1.0 / 255.0
) -> NDArray[np.float32]:
    """Stack ``H x W x 3`` uint8 images into one ``N x 3 x H x W`` float32 tensor times ``scale``.

    The default maps to ``[0, 1]``; YOLOX expects raw 0-255 values (``scale=1.0``).
    """
    if not images:
        raise ContractViolation("cannot build a tensor from an empty batch")
    batch = np.stack(images).astype(np.float32) * np.float32(scale)
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))

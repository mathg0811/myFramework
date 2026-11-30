"""Letterbox resizing plus the exact geometry to map outputs back (ARCHITECTURE §3, warning 1).

Pure numpy (DP-7). Resampling is nearest-neighbour, which is enough for fake and test models; real
models switch to an OpenCV-backed resize behind the same function in M2 without changing callers.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from visionarch.core.errors import ContractViolation
from visionarch.core.model import ImageTransform


def letterbox(
    pixels: NDArray[np.uint8], size: tuple[int, int], *, pad_value: int = 114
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
    ys = np.clip(((np.arange(new_h) + 0.5) * in_h / new_h).astype(np.intp), 0, in_h - 1)
    xs = np.clip(((np.arange(new_w) + 0.5) * in_w / new_w).astype(np.intp), 0, in_w - 1)
    resized = pixels[ys][:, xs]
    pad_x, pad_y = (out_w - new_w) // 2, (out_h - new_h) // 2
    canvas = np.full((out_h, out_w, *pixels.shape[2:]), pad_value, np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    transform = ImageTransform(
        scale_x=new_w / in_w, scale_y=new_h / in_h, pad_x=float(pad_x), pad_y=float(pad_y)
    )
    return canvas, transform


def to_nchw_float(images: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
    """Stack ``H x W x 3`` uint8 images into one ``N x 3 x H x W`` float32 tensor in ``[0, 1]``."""
    if not images:
        raise ContractViolation("cannot build a tensor from an empty batch")
    batch = np.stack(images).astype(np.float32) / 255.0
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))

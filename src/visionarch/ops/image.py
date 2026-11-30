"""Image resampling in pure numpy (DP-7).

``resize_bilinear`` follows OpenCV's ``INTER_LINEAR`` convention (half-pixel centres, edge
clamping), so models trained with OpenCV preprocessing see the same input. Faster resizing (OpenCV,
GPU) is an M6 optimization behind the same functions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from visionarch.core.errors import ContractViolation


def _check(size: tuple[int, int]) -> None:
    if size[0] < 1 or size[1] < 1:
        raise ContractViolation(f"resize size must be positive, got {size}")


def resize_nearest(pixels: NDArray[np.uint8], size: tuple[int, int]) -> NDArray[np.uint8]:
    """Nearest-neighbour resize of ``H x W [x C]`` to ``size`` = ``(width, height)``."""
    _check(size)
    out_w, out_h = size
    in_h, in_w = pixels.shape[:2]
    ys = np.clip(((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.intp), 0, in_h - 1)
    xs = np.clip(((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.intp), 0, in_w - 1)
    resized: NDArray[np.uint8] = pixels[ys][:, xs]
    return resized


def resize_bilinear(pixels: NDArray[np.uint8], size: tuple[int, int]) -> NDArray[np.uint8]:
    """Bilinear resize of ``H x W [x C]`` uint8 to ``(width, height)`` with OpenCV semantics."""
    _check(size)
    out_w, out_h = size
    in_h, in_w = pixels.shape[:2]

    def axis(
        n_out: int, n_in: int
    ) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float32]]:
        src = (np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5
        src = np.clip(src, 0, n_in - 1)
        low = np.floor(src).astype(np.intp)
        high = np.minimum(low + 1, n_in - 1)
        return low, high, (src - low).astype(np.float32)

    y0, y1, wy = axis(out_h, in_h)
    x0, x1, wx = axis(out_w, in_w)
    img = pixels.astype(np.float32)
    if img.ndim == 3:
        wx_, wy_ = wx[None, :, None], wy[:, None, None]
    else:
        wx_, wy_ = wx[None, :], wy[:, None]
    top = img[y0][:, x0] * (1 - wx_) + img[y0][:, x1] * wx_
    bottom = img[y1][:, x0] * (1 - wx_) + img[y1][:, x1] * wx_
    out = top * (1 - wy_) + bottom * wy_
    resized: NDArray[np.uint8] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return resized

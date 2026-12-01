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


def affine_crop(
    pixels: NDArray[np.uint8],
    origin: tuple[float, float],
    scale: tuple[float, float],
    size: tuple[int, int],
    *,
    border: int = 0,
) -> NDArray[np.uint8]:
    """Crop-and-resize without rotation, like ``cv2.warpAffine`` with ``INTER_LINEAR``.

    Output pixel ``(x, y)`` samples the source at ``(x / scale_x + origin_x, y / scale_y +
    origin_y)``, the inverse of :meth:`visionarch.core.model.ImageTransform.to_model` with a crop
    origin. Samples outside the source take ``border``.

    Args:
        pixels: ``H x W [x C]`` uint8 source.
        origin: Source coordinates ``(x0, y0)`` that map to output pixel ``(0, 0)``.
        scale: Output pixels per source pixel ``(scale_x, scale_y)``.
        size: Output ``(width, height)``.
        border: Value for samples outside the source.
    """
    _check(size)
    if scale[0] <= 0 or scale[1] <= 0:
        raise ContractViolation(f"affine_crop scale must be positive, got {scale}")
    out_w, out_h = size
    in_h, in_w = pixels.shape[:2]
    src_x = np.arange(out_w, dtype=np.float64) / scale[0] + origin[0]
    src_y = np.arange(out_h, dtype=np.float64) / scale[1] + origin[1]
    x0, y0 = np.floor(src_x).astype(np.intp), np.floor(src_y).astype(np.intp)
    wx, wy = (src_x - x0).astype(np.float32), (src_y - y0).astype(np.float32)
    padded = np.full((in_h + 2, in_w + 2, *pixels.shape[2:]), border, np.float32)
    padded[1:-1, 1:-1] = pixels
    xi0, xi1 = np.clip(x0 + 1, 0, in_w + 1), np.clip(x0 + 2, 0, in_w + 1)
    yi0, yi1 = np.clip(y0 + 1, 0, in_h + 1), np.clip(y0 + 2, 0, in_h + 1)
    if pixels.ndim == 3:
        wx_, wy_ = wx[None, :, None], wy[:, None, None]
    else:
        wx_, wy_ = wx[None, :], wy[:, None]
    top = padded[yi0][:, xi0] * (1 - wx_) + padded[yi0][:, xi1] * wx_
    bottom = padded[yi1][:, xi0] * (1 - wx_) + padded[yi1][:, xi1] * wx_
    out = top * (1 - wy_) + bottom * wy_
    cropped: NDArray[np.uint8] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return cropped

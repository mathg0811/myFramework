"""Image resampling in pure numpy (DP-7).

``resize_bilinear`` follows OpenCV's ``INTER_LINEAR`` convention (half-pixel centres, edge
clamping), so models trained with OpenCV preprocessing see the same input. Faster resizing (OpenCV,
GPU) is an M6 optimization behind the same functions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ContractViolation


def _check(size: tuple[int, int]) -> None:
    if size[0] < 1 or size[1] < 1:
        raise ContractViolation(f"resize size must be positive, got {size}")


def _bilinear(
    pixels: NDArray[np.uint8],
    rows: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float32]],
    cols: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float32]],
) -> NDArray[np.uint8]:
    """Blend the four neighbours of every output pixel (indices already inside the source).

    Only the ``out_h x out_w`` samples are gathered, in uint8, before any float conversion: cost
    scales with the output, never with the source frame (a 1080p frame is ~25 MB as float32).
    """
    y0, y1, wy = rows
    x0, x1, wx = cols
    if pixels.ndim == 3:
        wx_, wy_ = wx[None, :, None], wy[:, None, None]
    else:
        wx_, wy_ = wx[None, :], wy[:, None]
    rows0, rows1 = pixels.take(y0, axis=0), pixels.take(y1, axis=0)  # row slabs: plain copies
    # top = p00 * (1 - wx) + p01 * wx, then out = top * (1 - wy) + bottom * wy — evaluated in
    # place, in that order, so float32 rounding (and every output pixel) matches the textbook form.
    top = rows0.take(x0, axis=1).astype(np.float32)
    top *= 1 - wx_
    tmp = rows0.take(x1, axis=1).astype(np.float32)
    tmp *= wx_
    top += tmp
    bottom = rows1.take(x0, axis=1).astype(np.float32)
    bottom *= 1 - wx_
    np.multiply(rows1.take(x1, axis=1), wx_, out=tmp, casting="unsafe")
    bottom += tmp
    top *= 1 - wy_
    bottom *= wy_
    top += bottom
    np.rint(top, out=top)
    np.clip(top, 0, 255, out=top)
    blended: NDArray[np.uint8] = top.astype(np.uint8)
    return blended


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

    return _bilinear(pixels, axis(out_h, in_h), axis(out_w, in_w))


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
    origin_y)``, the inverse of :meth:`visionarch.shared.core.model.ImageTransform.to_model` with
    a crop origin. Samples outside the source take ``border``.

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
    # Neighbours outside the source read ``border``: sample a one-pixel bordered copy of only the
    # source window the crop touches, never the whole frame.
    left, top = min(max(int(x0[0]), 0), in_w), min(max(int(y0[0]), 0), in_h)
    # Clamped below by left / top: a negative bound would index from the end when slicing.
    right, bottom = max(min(int(x0[-1]) + 2, in_w), left), max(min(int(y0[-1]) + 2, in_h), top)
    window_w, window_h = right - left, bottom - top
    window = np.full((window_h + 2, window_w + 2, *pixels.shape[2:]), border, np.uint8)
    window[1 : window_h + 1, 1 : window_w + 1] = pixels[top:bottom, left:right]

    def axis(
        low: NDArray[np.intp], start: int, n: int
    ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        shifted = low - start + 1  # index into the bordered window
        return np.clip(shifted, 0, n + 1), np.clip(shifted + 1, 0, n + 1)

    def border_mask(low: NDArray[np.intp], n_in: int) -> tuple[NDArray[np.bool_], ...]:
        return (low < 0) | (low >= n_in), (low + 1 < 0) | (low + 1 >= n_in)

    yi0, yi1 = axis(y0, top, window_h)
    xi0, xi1 = axis(x0, left, window_w)
    # Clipping into the window can land on a real pixel for samples far outside the source; force
    # those to the border column / row, as the padded-frame formulation did.
    by0, by1 = border_mask(y0, in_h)
    bx0, bx1 = border_mask(x0, in_w)
    yi0, yi1 = np.where(by0, 0, yi0), np.where(by1, 0, yi1)
    xi0, xi1 = np.where(bx0, 0, xi0), np.where(bx1, 0, xi1)
    return _bilinear(window, (yi0, yi1, wy), (xi0, xi1, wx))

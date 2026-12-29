from __future__ import annotations

import tracemalloc
from collections.abc import Callable

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from visionarch.modules.tasks.common.letterbox import letterbox
from visionarch.shared.core import ContractViolation
from visionarch.shared.ops.image import affine_crop, resize_bilinear, resize_nearest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("w", "h"), [(40, 30), (200, 150), (64, 64), (33, 97)])
def test_bilinear_matches_opencv(w: int, h: int) -> None:
    rng = np.random.default_rng(0)
    color = rng.integers(0, 256, (61, 83, 3), dtype=np.uint8)
    gray = color[..., 0].copy()
    for image in (color, gray):
        ours = resize_bilinear(image, (w, h)).astype(np.int16)
        reference = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.int16)
        assert ours.shape == reference.shape
        assert np.abs(ours - reference).max() <= 1  # OpenCV uses fixed-point weights


def test_nearest_and_validation() -> None:
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    np.testing.assert_array_equal(resize_nearest(image, (2, 2)), [[5, 7], [13, 15]])
    with pytest.raises(ContractViolation):
        resize_bilinear(image, (0, 2))


def test_top_left_letterbox() -> None:
    image = np.full((50, 100, 3), 200, np.uint8)
    out, transform = letterbox(image, (64, 64), align="top_left", interpolation="bilinear")
    assert transform.pad_x == 0 and transform.pad_y == 0
    assert out[:32].min() == 200 and out[32:].max() == 114


@pytest.mark.parametrize(
    ("origin", "scale", "size"),
    [
        ((10.3, 5.7), (1.6, 1.4), (48, 64)),
        ((-20.0, -15.0), (0.7, 0.9), (192, 256)),
        ((140.0, 100.0), (2.0, 2.0), (40, 40)),
        ((-500.0, -400.0), (1.0, 1.0), (30, 20)),  # wholly above-left of the frame
        ((300.0, 250.0), (1.0, 1.0), (30, 20)),  # wholly below-right
        ((-5.5, 100.5), (0.3, 3.0), (90, 70)),  # downscaled, straddling two edges
    ],
)
def test_affine_crop_matches_warp_affine(
    origin: tuple[float, float], scale: tuple[float, float], size: tuple[int, int]
) -> None:
    image = np.random.default_rng(1).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    matrix = np.array([[scale[0], 0, -origin[0] * scale[0]], [0, scale[1], -origin[1] * scale[1]]])
    reference = cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR, borderValue=0)
    ours = affine_crop(image, origin, scale, size)
    assert np.abs(ours.astype(int) - reference.astype(int)).max() <= 1
    gray = affine_crop(image[..., 0], origin, scale, size)
    assert gray.shape == (size[1], size[0])
    with pytest.raises(ContractViolation):
        affine_crop(image, origin, (0.0, 1.0), size)


def test_affine_crop_border_value() -> None:
    image = np.full((20, 30, 3), 255, np.uint8)
    outside = affine_crop(image, (-100.0, -100.0), (1.0, 1.0), (8, 6), border=7)
    assert outside.shape == (6, 8, 3) and (outside == 7).all()
    edge = affine_crop(image, (-2.0, 0.0), (1.0, 1.0), (4, 4), border=7)
    assert (edge[:, :2] == 7).all() and (edge[:, 2:] == 255).all()


@pytest.mark.parametrize(
    ("resample", "limit_mib"),
    [
        (lambda image: resize_bilinear(image, (640, 360)), 24),  # was 40
        (lambda image: affine_crop(image, (800.0, 300.0), (0.4, 0.4), (192, 256)), 8),  # was 31
    ],
    ids=["resize", "crop"],
)
def test_memory_scales_with_the_output_not_the_frame(
    resample: Callable[[NDArray[np.uint8]], object], limit_mib: int
) -> None:
    """A 1080p frame is ~24 MiB as float32; converting it whole (per person crop) was the
    bottleneck of top-down pose on CPU (#38)."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    tracemalloc.start()
    try:
        resample(frame)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < limit_mib * 2**20

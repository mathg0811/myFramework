from __future__ import annotations

import numpy as np
import pytest

from visionarch.core import ContractViolation
from visionarch.ops.image import resize_bilinear, resize_nearest
from visionarch.tasks.common.letterbox import letterbox

cv2 = pytest.importorskip("cv2")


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
    ],
)
def test_affine_crop_matches_warp_affine(
    origin: tuple[float, float], scale: tuple[float, float], size: tuple[int, int]
) -> None:
    from visionarch.ops.image import affine_crop

    image = np.random.default_rng(1).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    matrix = np.array([[scale[0], 0, -origin[0] * scale[0]], [0, scale[1], -origin[1] * scale[1]]])
    reference = cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR, borderValue=0)
    ours = affine_crop(image, origin, scale, size)
    assert np.abs(ours.astype(int) - reference.astype(int)).max() <= 1
    gray = affine_crop(image[..., 0], origin, scale, size)
    assert gray.shape == (size[1], size[0])
    with pytest.raises(ContractViolation):
        affine_crop(image, origin, (0.0, 1.0), size)

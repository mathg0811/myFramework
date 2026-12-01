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

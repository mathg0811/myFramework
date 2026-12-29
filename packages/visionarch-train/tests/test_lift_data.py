"""Lifting windows: the perspective normalization and the input corruption (#106)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from visionarch.apps.testing import STANDING_COCO17
from visionarch_train.lift_data import (
    HIPS,
    LiftSplit,
    Noise,
    corrupt,
    normalize,
    sample,
    window_starts,
)


def _person(depth: float, frames: int = 20) -> np.ndarray:
    """(T, 17, 3) camera-frame joints of a 1.8 m person ``depth`` metres away, walking sideways."""
    x = (STANDING_COCO17[:, 0] - 0.5) * 1.8
    y = (STANDING_COCO17[:, 1] - 0.5) * 1.8
    body = np.stack([x, y, np.zeros(17)], axis=-1)
    walk = np.linspace(0, 0.5, frames)[:, None, None] * np.array([1.0, 0.0, 0.0])
    out: np.ndarray = (body[None] + walk + np.array([0.0, 0.0, depth])).astype(np.float32)
    return out


def _project(j3d: np.ndarray) -> np.ndarray:
    out: np.ndarray = (j3d[..., :2] / j3d[..., 2:3]).astype(np.float32)
    return out


def test_normalization_removes_distance() -> None:
    near, far = _person(3.0), _person(9.0)
    ones = np.ones((20, 17), np.float32)
    xn, _, yn, sn = normalize(_project(near), ones, near)
    xf, _, yf, sf = normalize(_project(far), ones, far)
    assert yn is not None and yf is not None
    assert np.allclose(xn, xf, atol=1e-5) and np.allclose(yn, yf, atol=1e-5)
    assert sf[0] == pytest.approx(sn[0], rel=1e-4)  # z * s: the same body gives the same scale
    # Back to metres.
    root = near[:, HIPS].mean(axis=1)
    assert np.allclose(yn * sn[:, None, None] + root[:, None], near, atol=1e-5)


def test_missing_joints_are_zeroed_with_score_zero() -> None:
    j3d = _person(4.0)
    kp = _project(j3d)
    kp[3, 9] = np.nan
    score = np.ones((20, 17), np.float32)
    score[3, 9] = 0
    x, root, _, _ = normalize(kp, score, j3d)
    assert np.all(x[3, 9] == 0) and np.isfinite(x).all() and np.isfinite(root).all()
    kp[:, HIPS] = np.nan
    with pytest.raises(ValueError):
        normalize(kp, score)


def test_corruption_keeps_the_torso() -> None:
    kp = _project(_person(4.0))
    rng = np.random.default_rng(0)
    noisy, score = corrupt(kp, Noise(drop=0.9), rng)
    assert ((score > 0) == np.isfinite(noisy).all(axis=-1)).all()
    normalize(noisy, score)  # still solvable


def test_windows_and_samples(tmp_path: Path) -> None:
    j3d = np.concatenate([_person(4.0, 30), _person(5.0, 12)])
    kp = _project(j3d)
    path = tmp_path / "split.npz"
    np.savez(
        path, kp=kp, kp_rtm=np.full_like(kp, np.nan), score_rtm=np.zeros(kp.shape[:2], np.float32),
        j3d=j3d, t=np.arange(42, dtype=np.float32) / 90, offsets=np.array([0, 30, 42]),
    )  # fmt: skip
    split = LiftSplit.load(path)
    starts = window_starts(split, length=10, step=5, stride=2)
    assert {int(r) for r, _ in starts} == {0}  # the 12-frame record is too short for 19 frames
    x, _, y, _, t = sample(split, 0, 0, 10, 2, source="exact")
    assert x.shape == (10, 17, 3) and y.shape == (10, 17, 3) and t[1] == pytest.approx(2 / 90)
    assert not split.has_rtm(0)
    with pytest.raises(ValueError):
        sample(split, 0, 0, 10, 1, source="other")

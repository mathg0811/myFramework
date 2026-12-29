"""Training windows for 2D -> 3D lifting (the shared encoder of D-055), numpy only.

A split file (``build_sportspose_lift.py``) holds records of one camera's view of one sequence:
2D keypoints in normalized camera coordinates (``kp``: exact projection; ``kp_rtm`` /
``score_rtm``: a pose model's output, NaN where missing), 3D joints in the camera frame (``j3d``,
metres), and frame times.

**Perspective normalization.** Inputs and targets are made free of the person's distance and size:

- input: 2D minus the root (mid-hip) of each frame, divided by ``s``, the window's median 2D torso
  length (shoulder midpoint to hip midpoint); plus the root's own 2D track relative to the window's
  first root, divided by ``s`` (global motion);
- target: 3D minus the root 3D of each frame, divided by ``z_root * s`` per frame.

For a person far from the camera ``x / z - x_r / z_r ~ (X - X_r) / z_r``, so the two agree up to
the body's depth extent: the model learns pose, not stature. Metres come back by multiplying with
``z_root * s``, where ``z_root`` comes from the calibrated camera at inference (feet on the floor).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.skeletons import COCO17

F32 = NDArray[np.float32]
_K = COCO17.keypoints
HIPS = [_K.index("left_hip"), _K.index("right_hip")]
SHOULDERS = [_K.index("left_shoulder"), _K.index("right_shoulder")]


@dataclass(frozen=True, slots=True)
class LiftSplit:
    """One split, records concatenated along frames; record ``i`` is ``offsets[i]:offsets[i+1]``."""

    kp: F32
    kp_rtm: F32
    score_rtm: F32
    j3d: F32
    t: F32
    offsets: NDArray[np.int64]

    @classmethod
    def load(cls, path: Path) -> LiftSplit:
        """Read a split file."""
        with np.load(path, allow_pickle=False) as z:
            return cls(
                kp=z["kp"], kp_rtm=z["kp_rtm"], score_rtm=z["score_rtm"], j3d=z["j3d"],
                t=z["t"], offsets=z["offsets"],
            )  # fmt: skip

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def has_rtm(self, record: int) -> bool:
        """Whether the record has pose-model keypoints."""
        lo = int(self.offsets[record])
        return bool(np.isfinite(self.kp_rtm[lo : int(self.offsets[record + 1])]).any())


def window_starts(split: LiftSplit, length: int, step: int, stride: int = 1) -> NDArray[np.int64]:
    """``(N, 2)`` (record, first frame) of every window of ``length`` frames ``stride`` apart."""
    span = (length - 1) * stride + 1
    starts: list[tuple[int, int]] = []
    for r in range(len(split)):
        n = int(split.offsets[r + 1] - split.offsets[r])
        starts += [(r, s) for s in range(0, n - span + 1, step)]
    return np.asarray(starts, np.int64).reshape(-1, 2)


def _mid(points: F32, index: list[int]) -> F32:
    out: F32 = points[..., index, :].mean(axis=-2)
    return out


def normalize(kp: F32, score: F32, j3d: F32 | None = None) -> tuple[F32, F32, F32 | None, F32]:
    """Perspective-normalize one window (see the module docstring).

    Args:
        kp: ``(T, 17, 2)`` 2D keypoints in normalized camera coordinates; NaN = missing.
        score: ``(T, 17)`` confidence in ``[0, 1]``; 0 where missing.
        j3d: ``(T, 17, 3)`` camera-frame 3D joints, metres (training only).

    Returns:
        ``x`` ``(T, 17, 3)``: root-relative 2D / s and the score (missing joints zeroed);
        ``root`` ``(T, 2)``: root track relative to its first finite value / s;
        ``y`` ``(T, 17, 3)`` or None: root-relative 3D / (z_root * s);
        ``scale`` ``(T,)``: ``z_root * s`` (``s`` alone without ``j3d``), to turn ``y`` into metres.
    """
    ok = np.isfinite(kp).all(axis=-1) & (score > 0)
    root = _mid(kp, HIPS)
    torso = np.linalg.norm(_mid(kp, SHOULDERS) - root, axis=-1)
    valid = np.isfinite(torso) & ok[:, HIPS].all(axis=1) & ok[:, SHOULDERS].all(axis=1)
    s = float(np.median(torso[valid])) if valid.any() else float("nan")
    if not np.isfinite(s) or s <= 0:
        raise ValueError("normalize: no frame shows both hips and both shoulders")
    root_f = root.copy()
    first = root_f[np.isfinite(root_f).all(axis=1)][0]
    # Frames without a root keep the last known one (the model sees score 0 for their joints).
    for i in range(len(root_f)):
        if not np.isfinite(root_f[i]).all():
            root_f[i] = root_f[i - 1] if i else first
    x = np.zeros((*kp.shape[:2], 3), np.float32)
    x[..., :2] = np.where(ok[..., None], (kp - root_f[:, None]) / s, 0.0)
    x[..., 2] = np.where(ok, score, 0.0)
    root_track = ((root_f - first) / s).astype(np.float32)
    if j3d is None:
        return x, root_track, None, np.full(len(kp), s, np.float32)
    root3 = _mid(j3d, HIPS)
    scale = (root3[:, 2] * s).astype(np.float32)
    y = ((j3d - root3[:, None]) / scale[:, None, None]).astype(np.float32)
    return x, root_track, y, scale


@dataclass(frozen=True, slots=True)
class Noise:
    """Input corruption for exact projections, in normalized camera units (1e-3 ~ 1.4 px at f 1400).

    Args:
        sigma: Per-joint Gaussian jitter (median RTMPose error on SportsPose is ~1e-2 of the
            normalized image, mostly a per-joint offset, not frame-to-frame noise).
        bias_sigma: Per-window, per-joint constant offset (systematic keypoint placement).
        drop: Probability that a joint is missing in a frame (score 0).
    """

    sigma: float = 0.003
    bias_sigma: float = 0.006
    drop: float = 0.03


def corrupt(kp: F32, noise: Noise, rng: np.random.Generator) -> tuple[F32, F32]:
    """Exact 2D -> plausible pose-model 2D and scores."""
    t, j, _ = kp.shape
    jitter = rng.normal(0, noise.bias_sigma, (1, j, 2)) + rng.normal(0, noise.sigma, (t, j, 2))
    keep = rng.random((t, j)) >= noise.drop
    if not keep[:, HIPS + SHOULDERS].all(axis=1).any():  # keep the torso solvable in one frame
        keep[int(rng.integers(t)), HIPS + SHOULDERS] = True
    score = np.where(keep, rng.uniform(0.6, 1.0, (t, j)), 0.0).astype(np.float32)
    out: F32 = np.where(keep[..., None], kp + jitter, np.nan).astype(np.float32)
    return out, score


def sample(
    split: LiftSplit,
    record: int,
    start: int,
    length: int,
    stride: int,
    *,
    source: str,
    noise: Noise | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[F32, F32, F32, F32, F32]:
    """One training window: ``(x, root, y, scale, t)`` (see ``normalize``).

    Args:
        split: The split.
        record: Record index.
        start: First frame within the record.
        length: Frames in the window.
        stride: Frame step (1 = native frame rate).
        source: ``exact`` (projection, optionally corrupted by ``noise``) or ``rtm`` (pose model).
        noise: Corruption of exact projections; None = exact.
        rng: Random generator for the corruption.

    Raises:
        ValueError: Unknown source, or no frame shows the torso.
    """
    lo = int(split.offsets[record]) + start
    idx = lo + stride * np.arange(length)
    j3d = split.j3d[idx]
    t = split.t[idx] - split.t[idx[0]]
    if source == "rtm":
        kp, score = split.kp_rtm[idx], split.score_rtm[idx]
    elif source == "exact":
        kp = split.kp[idx]
        if noise is not None:
            kp, score = corrupt(kp, noise, rng or np.random.default_rng())
        else:
            score = np.ones(kp.shape[:2], np.float32)
    else:
        raise ValueError(f"sample: unknown source {source!r}")
    x, root, y, scale = normalize(kp, score, j3d)
    assert y is not None
    return x, root, y, scale, t.astype(np.float32)

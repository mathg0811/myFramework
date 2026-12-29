"""Body kinematics from keypoints: the 2D centre of mass (ADR-0002 §2.4).

The centre of mass (CoM) is the mass-weighted mean of body segment centres. Segment mass fractions
and centre positions follow the classic cadaver tables (Dempster, as tabulated by Winter,
*Biomechanics and Motor Control of Human Movement*); COCO17 has no hands, feet, or neck, so hands
fold into the forearms, feet into the shanks, and the head is placed at the mean of its visible
face points. In an image the result is the projection of a 3D estimate with these limits:

- segment fractions are population means (sex, build, and clothing shift them by a few percent);
- a missing segment is dropped and the rest renormalized, which moves the estimate toward the
  visible part — ``coverage`` (the visible mass fraction) says how much was dropped;
- keypoint jitter enters directly; the CoM is smoother than any single joint, but not smooth.

Callers that need metres combine this with a scale (court calibration or a gravity fit,
:mod:`visionarch.shared.ops.geometry`); the CoM itself stays in pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from visionarch.shared.core.errors import ContractViolation
from visionarch.shared.core.skeletons import COCO17


@dataclass(frozen=True, slots=True)
class Segment:
    """One body segment between two keypoint groups.

    Attributes:
        name: Segment name.
        proximal: Keypoint indices averaged into the proximal end.
        distal: Keypoint indices averaged into the distal end (empty: the segment is a point).
        mass: Fraction of body mass.
        centre: Position of the segment's centre of mass from proximal (0) to distal (1).
    """

    name: str
    proximal: tuple[int, ...]
    distal: tuple[int, ...]
    mass: float
    centre: float


def _k(name: str) -> int:
    return COCO17.keypoints.index(name)


_SHOULDERS = (_k("left_shoulder"), _k("right_shoulder"))
_HIPS = (_k("left_hip"), _k("right_hip"))

COCO17_SEGMENTS: tuple[Segment, ...] = (
    Segment(
        "head",
        (_k("nose"), _k("left_eye"), _k("right_eye"), _k("left_ear"), _k("right_ear")),
        (),
        0.081,
        0.0,
    ),
    Segment("trunk", _SHOULDERS, _HIPS, 0.497, 0.5),
    *(
        segment
        for side in ("left", "right")
        for segment in (
            Segment(
                f"{side}_upper_arm", (_k(f"{side}_shoulder"),), (_k(f"{side}_elbow"),), 0.028, 0.436
            ),
            Segment(
                f"{side}_forearm_hand", (_k(f"{side}_elbow"),), (_k(f"{side}_wrist"),), 0.022, 0.682
            ),
            Segment(f"{side}_thigh", (_k(f"{side}_hip"),), (_k(f"{side}_knee"),), 0.100, 0.433),
            Segment(
                f"{side}_shank_foot", (_k(f"{side}_knee"),), (_k(f"{side}_ankle"),), 0.061, 0.606
            ),
        )
    ),
)
"""COCO17 segment model; the mass fractions sum to 1."""


def _group_mean(
    points: NDArray[np.float64], valid: NDArray[np.bool_], indices: tuple[int, ...]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Mean of the valid points among ``indices`` per instance, and whether any was valid."""
    mask = valid[:, list(indices)].astype(np.float64)  # (N, G)
    count = mask.sum(axis=1)
    total = (points[:, list(indices)] * mask[..., None]).sum(axis=1)
    mean: NDArray[np.float64] = total / np.maximum(count, 1.0)[:, None]
    return mean, count > 0


def centre_of_mass(
    points: ArrayLike, valid: ArrayLike, *, segments: tuple[Segment, ...] = COCO17_SEGMENTS
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """2D centre of mass of N people from their keypoints.

    Args:
        points: ``(N, K, 2)`` keypoint positions in pixels.
        valid: ``(N, K)`` keypoint validity.
        segments: Segment model over the same skeleton.

    Returns:
        ``(com, coverage)``: ``(N, 2)`` CoM positions and ``(N,)`` visible mass fractions in
        ``[0, 1]``. Where nothing is visible the coverage is 0 and the CoM is meaningless (0, 0).

    Raises:
        ContractViolation: Mismatched shapes or a segment index beyond the skeleton.
    """
    p = np.asarray(points, np.float64)
    v = np.asarray(valid, np.bool_)
    if p.ndim != 3 or p.shape[2] != 2 or v.shape != p.shape[:2]:
        raise ContractViolation(f"centre_of_mass: points {p.shape} and valid {v.shape} mismatch")
    k = p.shape[1]
    if any(i >= k for s in segments for i in (*s.proximal, *s.distal)):
        raise ContractViolation(f"centre_of_mass: segment model needs more than {k} keypoints")
    n = p.shape[0]
    weighted = np.zeros((n, 2))
    coverage = np.zeros(n)
    for segment in segments:
        near, near_ok = _group_mean(p, v, segment.proximal)
        if segment.distal:
            far, far_ok = _group_mean(p, v, segment.distal)
            centre = near + segment.centre * (far - near)
            ok = near_ok & far_ok
        else:
            centre, ok = near, near_ok
        weight = np.where(ok, segment.mass, 0.0)
        weighted += centre * weight[:, None]
        coverage += weight
    com: NDArray[np.float64] = weighted / np.maximum(coverage, 1e-12)[:, None]
    return com, np.clip(coverage, 0.0, 1.0)

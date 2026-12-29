"""Failure injection for keypoint results (M5: every failure mode gets an injection test).

Used by the failure-injection report (:mod:`visionarch.apps.bench.failures`) and, through
:mod:`visionarch.apps.testing`, by unit tests. Clean motion comes from :func:`pose_track`; each
injector returns a copy of a result with one catalogued failure added (``docs/FAILURE_MODES.md``).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.results import KeypointsResult
from visionarch.shared.core.skeletons import SKELETONS

# A standing person in COCO-17 order, in units of body height (x right, y down; feet at y = 1).
STANDING_COCO17: NDArray[np.float64] = np.array(
    [
        [0.50, 0.06], [0.53, 0.04], [0.47, 0.04], [0.56, 0.06], [0.44, 0.06],  # face
        [0.62, 0.20], [0.38, 0.20],  # shoulders (left is on the image right: person faces camera)
        [0.66, 0.36], [0.34, 0.36],  # elbows
        [0.68, 0.50], [0.32, 0.50],  # wrists
        [0.58, 0.52], [0.42, 0.52],  # hips
        [0.59, 0.75], [0.41, 0.75],  # knees
        [0.60, 0.98], [0.40, 0.98],  # ankles
    ]
)  # fmt: skip


def pose_result(
    people: list[tuple[float, float, float]], *, skeleton: str = "coco17", score: float = 0.9
) -> KeypointsResult:
    """People standing at ``(x, y, height)`` pixels (top-left of the body box and its height)."""
    k = SKELETONS.get(skeleton).num_keypoints
    if k != len(STANDING_COCO17):
        raise ValueError(f"pose_result knows the coco17 template only, not {skeleton!r}")
    n = len(people)
    points = np.zeros((n, k, 2), np.float32)
    boxes = np.zeros((n, 4), np.float32)
    for i, (x, y, height) in enumerate(people):
        points[i] = STANDING_COCO17 * height + (x, y)
        boxes[i] = (x, y, x + height, y + height)
    return KeypointsResult(
        stream="cam0",
        skeleton=skeleton,
        boxes=boxes,
        box_scores=np.full(n, score, np.float32),
        points=points,
        point_scores=np.full((n, k), score, np.float32),
        valid=np.ones((n, k), bool),
    )


def pose_track(
    frames: int, *, fps: float = 25.0, speed: float = 2.0, height: float = 200.0
) -> list[KeypointsResult]:
    """One person walking right at ``speed`` body heights per second, plus a little arm swing."""
    track = []
    for f in range(frames):
        x = 50.0 + speed * height * f / fps
        result = pose_result([(x, 40.0, height)])
        swing = 0.03 * height * np.sin(2 * np.pi * f / fps)
        points = result.points.copy()
        points[0, [9, 10], 0] += np.float32(swing)
        track.append(_replace(result, points=points))
    return track


def spike_keypoint(
    result: KeypointsResult, person: int, keypoint: int, dx: float, dy: float
) -> KeypointsResult:
    """FM-PE-07 / FM-PE-04: one keypoint jumps by ``(dx, dy)`` pixels, score unchanged."""
    points = result.points.copy()
    points[person, keypoint] += np.array((dx, dy), np.float32)
    return _replace(result, points=points)


def stretch_bone(
    result: KeypointsResult, person: int, joint: int, end: int, factor: float
) -> KeypointsResult:
    """FM-PE-05 / FM-PE-08: move ``end`` along the bone ``joint → end`` by ``factor``."""
    points = result.points.copy()
    base = points[person, joint]
    points[person, end] = base + (points[person, end] - base) * np.float32(factor)
    return _replace(result, points=points)


def mirror_left_right(result: KeypointsResult, person: int) -> KeypointsResult:
    """FM-PE-06: exchange the left and right keypoints of one person."""
    mirror = np.arange(result.points.shape[1])
    for a, b in SKELETONS.get(result.skeleton).flip_pairs:
        mirror[a], mirror[b] = b, a
    points, scores, valid = result.points.copy(), result.point_scores.copy(), result.valid.copy()
    points[person] = points[person, mirror]
    scores[person] = scores[person, mirror]
    valid[person] = valid[person, mirror]
    return _replace(result, points=points, point_scores=scores, valid=valid)


def _replace(result: KeypointsResult, **arrays: NDArray[np.generic]) -> KeypointsResult:
    fields = {
        "boxes": result.boxes,
        "box_scores": result.box_scores,
        "points": result.points,
        "point_scores": result.point_scores,
        "valid": result.valid,
        **arrays,
    }
    return KeypointsResult(stream=result.stream, skeleton=result.skeleton, **fields)  # type: ignore[arg-type]

"""Keypoint failure injection for tests; implemented in :mod:`visionarch.apps.bench.injection`."""

from visionarch.apps.bench.injection import (
    STANDING_COCO17,
    mirror_left_right,
    pose_result,
    pose_track,
    spike_keypoint,
    stretch_bone,
)

__all__ = [
    "STANDING_COCO17",
    "mirror_left_right",
    "pose_result",
    "pose_track",
    "spike_keypoint",
    "stretch_bone",
]

"""Test doubles for building and testing pipelines without media files, models, or GPUs.

Production code never imports this package (import-linter contract in ``pyproject.toml``).
"""

from visionarch.apps.testing.doubles import ListSource, MemorySink, ScriptedModel, image_observation
from visionarch.apps.testing.injection import (
    STANDING_COCO17,
    mirror_left_right,
    pose_result,
    pose_track,
    spike_keypoint,
    stretch_bone,
)

__all__ = [
    "STANDING_COCO17",
    "ListSource",
    "MemorySink",
    "ScriptedModel",
    "image_observation",
    "mirror_left_right",
    "pose_result",
    "pose_track",
    "spike_keypoint",
    "stretch_bone",
]

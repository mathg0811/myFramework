"""Test doubles for building and testing pipelines without media files, models, or GPUs.

Production code never imports this package (import-linter contract in ``pyproject.toml``).
"""

from visionarch.testing.doubles import ListSource, MemorySink, ScriptedModel, image_observation
from visionarch.testing.injection import (
    mirror_left_right,
    pose_result,
    pose_track,
    spike_keypoint,
    stretch_bone,
)

__all__ = [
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

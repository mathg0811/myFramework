"""Data-engine contracts shared with training (ADR-0001 §4): immutable, validated, versioned.

Training may import this package and nothing else of ``visionarch_data`` (D-042).
"""

from visionarch_data.contracts.annotations import (
    AnnotationSet,
    FrameAnnotation,
    PoseInstance,
)
from visionarch_data.contracts.clips import ClipEntry, ClipManifest, Consent, MediaInfo, Tier
from visionarch_data.contracts.datasets import SPLITS, DatasetVersion, Split

__all__ = [
    "SPLITS",
    "AnnotationSet",
    "ClipEntry",
    "ClipManifest",
    "Consent",
    "DatasetVersion",
    "FrameAnnotation",
    "MediaInfo",
    "PoseInstance",
    "Split",
    "Tier",
]

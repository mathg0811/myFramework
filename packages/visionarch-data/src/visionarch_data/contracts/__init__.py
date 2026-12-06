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
from visionarch_data.contracts.events import EVENT_TYPES, CourtPoint, EventLabels, EventMark
from visionarch_data.contracts.review import FrameSignals, ReviewItem, ReviewQueue

__all__ = [
    "EVENT_TYPES",
    "SPLITS",
    "AnnotationSet",
    "ClipEntry",
    "ClipManifest",
    "Consent",
    "CourtPoint",
    "DatasetVersion",
    "EventLabels",
    "EventMark",
    "FrameAnnotation",
    "FrameSignals",
    "MediaInfo",
    "PoseInstance",
    "ReviewItem",
    "ReviewQueue",
    "Split",
    "Tier",
]

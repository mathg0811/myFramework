"""Label clips with a teacher pipeline (ADR-0001 ``pseudo_label``).

Any pipeline config works as a teacher: its source is replaced by each clip (read through
``data://``), its sinks still run (an audit trail of the teacher), and a collector turns the
keypoint output into teacher annotations plus :class:`FrameSignals` for review selection.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visionarch.adapters.io.data_paths import DATA_SCHEME
from visionarch.apps.build import build_runner
from visionarch.apps.config.loader import load_config, with_source
from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.guard import VerdictLevel
from visionarch.shared.core.io import ResultRecord
from visionarch.shared.core.results import KeypointsResult
from visionarch_data.contracts import (
    AnnotationSet,
    ClipEntry,
    FrameAnnotation,
    PoseInstance,
)
from visionarch_data.contracts.review import FrameSignals


@dataclass(frozen=True)
class TeacherRun:
    """Annotations and signals from one teacher run over a set of clips."""

    annotations: AnnotationSet
    signals: tuple[FrameSignals, ...]


class _Collector:
    """Sink that keeps every record of one clip."""

    def __init__(self) -> None:
        self.records: list[ResultRecord] = []

    def write(self, record: ResultRecord) -> None:
        self.records.append(record)

    def flush(self) -> None:
        """Nothing buffered."""

    def close(self) -> None:
        """Nothing to release."""


def pseudo_label(
    config_path: str | Path,
    clips: Sequence[ClipEntry],
    *,
    name: str,
    output: str = "pose",
    visible_threshold: float = 0.3,
    stride: int = 1,
) -> TeacherRun:
    """Run the teacher on every clip and collect annotations and signals.

    Args:
        config_path: Pipeline config of the teacher (its source is replaced per clip).
        clips: Clips to label (from the clip manifest).
        name: Name of the resulting annotation set.
        output: Keypoint output of the teacher pipeline.
        visible_threshold: Keypoints below this confidence are left unlabelled (visibility 0).
        stride: Label every ``stride``-th frame.

    Raises:
        ConfigError: If the config or a clip cannot be used, or the output is not keypoints.
    """
    if not clips:
        raise ConfigError("pseudo-labelling needs at least one clip")
    if not 0 <= visible_threshold <= 1 or stride < 1:
        raise ConfigError("visible_threshold must be in [0, 1] and stride >= 1")
    path = Path(config_path)
    config = load_config(path)
    frames: list[FrameAnnotation] = []
    signals: list[FrameSignals] = []
    for clip in clips:
        clip_config = with_source(
            config,
            {
                "type": "video_file",
                "path": DATA_SCHEME + clip.path,
                "source_id": clip.id,
                "stride": stride,
            },
        )
        collector = _Collector()
        build_runner(clip_config, extra_sinks=[collector]).run()
        for record in collector.records:
            annotation, signal = _convert(record, clip.id, output, visible_threshold)
            if annotation is not None:
                frames.append(annotation)
            signals.append(signal)
    config_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    annotations = AnnotationSet(
        name=name, source="teacher", frames=tuple(frames), config_sha256=config_sha
    )
    return TeacherRun(annotations, tuple(sorted(signals, key=lambda s: (s.clip_id, s.frame))))


def _convert(
    record: ResultRecord, clip_id: str, output: str, threshold: float
) -> tuple[FrameAnnotation | None, FrameSignals]:
    verdicts = tuple(
        f"{v.rule_id}:{v.level}" for v in record.verdicts if v.level is not VerdictLevel.PASS
    )
    result = record.predictions.get(output)
    if result is None:  # emptied by a fallback or a rejecting guardrail: no label, but a signal
        return None, FrameSignals(
            clip_id=clip_id,
            frame=record.obs_id,
            instances=0,
            min_box_score=0.0,
            mean_keypoint_score=0.0,
            verdicts=(*verdicts, f"{output}:missing"),
        )
    if not isinstance(result, KeypointsResult):
        raise ConfigError(f"teacher output {output!r} is {result.kind!r}, expected keypoints")
    instances: list[PoseInstance] = []
    for i in range(len(result)):
        try:
            instances.append(
                PoseInstance(
                    box=result.boxes[i],
                    points=result.points[i],
                    visibility=np.where(
                        result.valid[i] & (result.point_scores[i] >= threshold), 2, 0
                    ).astype(np.int8),
                    score=float(result.box_scores[i]),
                )
            )
        except ContractViolation:  # e.g. an inverted box: dropped, and the frame is flagged
            verdicts = (*verdicts, "pseudo_label:invalid_instance")
    annotation = FrameAnnotation(
        clip_id=clip_id,
        frame=record.obs_id,
        skeleton=result.skeleton,
        instances=tuple(instances),
        provenance=f"teacher:{record.model_id}",
    )
    signal = FrameSignals(
        clip_id=clip_id,
        frame=record.obs_id,
        instances=len(result),
        min_box_score=float(result.box_scores.min()) if len(result) else 1.0,
        mean_keypoint_score=float(result.point_scores.mean()) if len(result) else 1.0,
        verdicts=verdicts,
    )
    return annotation, signal

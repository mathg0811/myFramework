"""Top-down pose: detector → guarded persons → batched crops → RTMPose (D-011, ARCHITECTURE §5.11).

The composite is itself a :class:`~visionarch.shared.core.model.TaskModel`, so the pipeline does not
know it chains two models. Person guardrails run between the two models — before any crop is made
— and their verdicts reach the record through
:class:`~visionarch.shared.core.model.VerdictSource` (DP-4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from visionarch.modules.tasks.pose.rtmpose import IMAGENET_MEAN, IMAGENET_STD, RtmPose
from visionarch.shared.core.backend import InferenceBackend
from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.guard import GuardContext, Guardrail, Verdict, VerdictLevel
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.model import TASK_MODELS, TaskModel
from visionarch.shared.core.observation import Observation
from visionarch.shared.core.results import DetectionsResult, KeypointsResult, Prediction, Result


class TopDownPose:
    """Detections plus keypoints of the detected persons.

    Outputs: ``detections`` (the detector's result, unchanged) and ``pose`` (keypoints of the
        persons
    that passed ``person_guards``).

    Args:
        backend: Loaded pose backend (injected by the assembler).
        detector: Task model producing detections (built from its nested config).
        person_guards: Guardrails applied to the persons before cropping, e.g. ``geometry_sanity``,
            ``confidence_floor``, ``person_cap``.
        person_class: Class id of persons in the detector's output.
        detector_output: Name of the detector output to read and to pass through.
        pose_output: Name of the keypoints output.
        skeleton: Registered skeleton of the pose model.
        padding: Person-box enlargement before cropping.
        split_ratio: SimCC bins per pixel.
        color: Channel order of the pose model.
        mean: Pose normalization mean (model channel order).
        std: Pose normalization standard deviation (model channel order).
        metrics: Metrics sink.
    """

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        detector: TaskModel,
        person_guards: list[Guardrail] | None = None,
        person_class: int = 0,
        detector_output: str = "detections",
        pose_output: str = "pose",
        skeleton: str = "coco17",
        padding: float = 1.25,
        split_ratio: float = 2.0,
        color: Literal["rgb", "bgr"] = "rgb",
        mean: list[float] | None = None,
        std: list[float] | None = None,
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if detector.output_spec.get(detector_output) != DetectionsResult.kind:
            raise ConfigError(
                f"top_down_pose needs a detector with a {detector_output!r} detections output, "
                f"got {dict(detector.output_spec)}"
            )
        if detector_output == pose_output:
            raise ConfigError("detector_output and pose_output must differ")
        self._detector = detector
        self._guards = tuple(person_guards or ())
        self._person_class = person_class
        self._det_out = detector_output
        self._pose_out = pose_output
        self._pose = RtmPose(
            backend,
            skeleton=skeleton,
            padding=padding,
            split_ratio=split_ratio,
            color=color,
            mean=mean or IMAGENET_MEAN,
            std=std or IMAGENET_STD,
            metrics=metrics,
        )
        self._metrics = metrics
        self._pending: list[list[Verdict]] = []
        self.model_id = f"top_down[{detector.model_id}+{self._pose.model_id}]"
        self.input_spec = detector.input_spec
        self.output_spec: Mapping[str, str] = {
            detector_output: DetectionsResult.kind,
            pose_output: KeypointsResult.kind,
        }

    def predict(self, batch: Sequence[Observation]) -> list[Prediction]:
        """Detect, guard persons, and estimate their poses, per observation."""
        with self._metrics.span("model.detector_s", model=self._detector.model_id):
            detections = self._detector.predict(batch)
        predictions: list[Prediction] = []
        self._pending = []
        for obs, prediction in zip(batch, detections, strict=True):
            found = prediction[self._det_out]
            if not isinstance(found, DetectionsResult):  # pragma: no cover - checked at assembly
                raise ContractViolation(f"detector output {self._det_out!r} is not detections")
            persons, verdicts = self._guard(
                found.select(found.class_ids == self._person_class), obs
            )
            image = obs.image(found.stream)
            pose = self._pose.estimate(image.pixels, found.stream, persons.boxes, persons.scores)
            predictions.append({self._det_out: found, self._pose_out: pose})
            self._pending.append(verdicts)
        return predictions

    def take_verdicts(self) -> list[list[Verdict]]:
        """Person-guard verdicts of the last ``predict`` (VerdictSource)."""
        pending, self._pending = self._pending, []
        return pending

    def _guard(
        self, persons: DetectionsResult, obs: Observation
    ) -> tuple[DetectionsResult, list[Verdict]]:
        ctx = GuardContext(observation=obs, model_id=self.model_id)
        verdicts: list[Verdict] = []
        current: Result = persons
        for guard in self._guards:
            if DetectionsResult.kind not in guard.applies_to:
                continue
            verdict = guard.check("persons", current, ctx)
            verdicts.append(verdict)
            if verdict.level is VerdictLevel.REJECTED:
                return DetectionsResult.empty(persons.stream, persons.labels), verdicts
            if verdict.refined is not None:
                current = verdict.refined
        if not isinstance(current, DetectionsResult):
            raise ContractViolation("a person guard refined detections into another kind")
        return current, verdicts


TASK_MODELS.add("top_down_pose", TopDownPose)

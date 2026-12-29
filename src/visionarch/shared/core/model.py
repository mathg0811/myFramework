"""Task model: the model boundary (`docs/ARCHITECTURE.md` §5.5).

The pipeline knows only :class:`TaskModel`. A single forward pass, a composite (detector → pose),
or a generation loop (VLM / VLA) all look the same from outside: observations in, named
predictions out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ContractViolation, NumericalInstability
from visionarch.shared.core.guard import Verdict
from visionarch.shared.core.observation import Observation, ObservationSpec
from visionarch.shared.core.registry import Registry
from visionarch.shared.core.results import Prediction
from visionarch.shared.core.types import TensorLike


@dataclass(frozen=True, kw_only=True, slots=True)
class ImageTransform:
    """Geometry applied by pre-processing, carried to post-processing to map outputs back.

    A point in the original frame ``p`` maps to model input coordinates as
    ``(p - crop) * scale + pad``; :meth:`to_original` inverts it.

    Attributes:
        scale_x: Horizontal resize factor (model pixels per original pixel).
        scale_y: Vertical resize factor.
        pad_x: Left padding added by letterboxing, in model pixels.
        pad_y: Top padding added by letterboxing, in model pixels.
        crop_x0: Left edge of the crop in the original frame (top-down pose), in original pixels.
        crop_y0: Top edge of the crop in the original frame.
    """

    scale_x: float = 1.0
    scale_y: float = 1.0
    pad_x: float = 0.0
    pad_y: float = 0.0
    crop_x0: float = 0.0
    crop_y0: float = 0.0

    def __post_init__(self) -> None:
        if not (self.scale_x > 0 and self.scale_y > 0):
            raise ContractViolation("ImageTransform scales must be positive")

    def to_model(self, points: NDArray[Any]) -> NDArray[np.float64]:
        """Map ``(..., 2)`` original-frame points to model input coordinates."""
        p = np.asarray(points, np.float64)
        x = (p[..., 0] - self.crop_x0) * self.scale_x + self.pad_x
        y = (p[..., 1] - self.crop_y0) * self.scale_y + self.pad_y
        return np.stack([x, y], axis=-1)

    def to_original(self, points: NDArray[Any]) -> NDArray[np.float64]:
        """Map ``(..., 2)`` model input coordinates back to original-frame pixels."""
        p = np.asarray(points, np.float64)
        x = (p[..., 0] - self.pad_x) / self.scale_x + self.crop_x0
        y = (p[..., 1] - self.pad_y) / self.scale_y + self.crop_y0
        return np.stack([x, y], axis=-1)

    def boxes_to_original(self, boxes: NDArray[Any]) -> NDArray[np.float64]:
        """Map ``(N, 4)`` ``x1, y1, x2, y2`` boxes back to original-frame pixels."""
        b = np.asarray(boxes, np.float64).reshape(-1, 2, 2)
        return self.to_original(b).reshape(-1, 4)


def ensure_finite(outputs: Mapping[str, TensorLike]) -> None:
    """Raise :class:`NumericalInstability` if any floating-point output contains NaN or Inf.

    Post-processors call this on raw backend outputs before building results, so a numeric failure
    (e.g. FP16 overflow, FM-RT-01) becomes an :class:`~visionarch.shared.core.errors.InferenceError`
    handled by the fallback policy, instead of a ``ContractViolation`` from a result constructor.
    """
    for name, value in outputs.items():
        if np.issubdtype(value.dtype, np.floating) and not np.all(np.isfinite(value)):
            raise NumericalInstability(f"backend output {name!r} contains NaN or Inf")


PreprocessMeta: TypeAlias = Mapping[str, ImageTransform]
"""Per input stream: the geometry pre-processing applied to it."""


class Preprocessor(Protocol):
    """Observations → backend input tensors, plus the geometry needed to undo it."""

    def __call__(
        self, batch: Sequence[Observation]
    ) -> tuple[dict[str, TensorLike], Sequence[PreprocessMeta]]:
        """Pre-process a batch."""
        ...


class Postprocessor(Protocol):
    """Backend output tensors → predictions in original-frame coordinates."""

    def __call__(
        self, outputs: Mapping[str, TensorLike], metas: Sequence[PreprocessMeta]
    ) -> Sequence[Prediction]:
        """Post-process a batch."""
        ...


class TaskModel(Protocol):
    """The only model abstraction the pipeline knows.

    Attributes:
        model_id: Traceability id: name + version + precision.
        input_spec: Streams the model needs; checked against the source at assembly.
        output_spec: Output name → result kind, e.g. ``{"pose": "keypoints"}``.
    """

    model_id: str
    input_spec: ObservationSpec
    output_spec: Mapping[str, str]

    def predict(self, batch: Sequence[Observation]) -> Sequence[Prediction]:
        """One prediction (named outputs) per observation, in the same order."""
        ...


@runtime_checkable
class VerdictSource(Protocol):
    """Optional for task models that apply guardrails internally (composites, §5.11).

    After each ``predict`` the runner calls :meth:`take_verdicts` and records the verdicts with the
    observation, so internal decisions are never silent (DP-4).
    """

    def take_verdicts(self) -> Sequence[Sequence[Verdict]]:
        """Verdicts of the last ``predict``, one sequence per observation; clears them."""
        ...


TASK_MODELS: Registry[type[TaskModel]] = Registry("task model")

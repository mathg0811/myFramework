"""Results: open, registered output kinds (`docs/ARCHITECTURE.md` §5.3).

Structural invariants (shapes, dtypes, finiteness, value ranges) are enforced at construction, so
an invalid result cannot exist. Whether a *valid* result is *plausible* (a box outside the frame,
an impossible pose) is a guardrail decision, not a contract: models are allowed to be wrong,
implementations are not.

Standard kinds store one numpy array per field (struct-of-arrays) so post-processing and
guardrails stay vectorized. Projects add kinds by subclassing :class:`Result` and decorating it
with :func:`register_result_kind`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Self, TypeAlias, TypeVar, get_args

import numpy as np
from numpy.typing import DTypeLike, NDArray

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.registry import Registry
from visionarch.shared.core.skeletons import SKELETONS
from visionarch.shared.core.types import Timestamp, freeze_array


class Result(ABC):
    """Base class of every model output kind.

    Subclasses define ``kind`` (registry key) and may bump ``schema_version`` when their serialized
    form changes.
    """

    kind: ClassVar[str]
    schema_version: ClassVar[int] = 1

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data, including ``kind`` and ``schema_version``."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild an instance from :meth:`to_dict` output."""

    def _header(self) -> dict[str, Any]:
        return {"kind": self.kind, "schema_version": self.schema_version}

    @classmethod
    def _check_header(cls, data: Mapping[str, Any]) -> None:
        if data.get("kind") != cls.kind:
            raise ContractViolation(f"expected kind {cls.kind!r}, got {data.get('kind')!r}")
        if data.get("schema_version") != cls.schema_version:
            raise ContractViolation(
                f"{cls.kind}: unsupported schema_version {data.get('schema_version')!r} "
                f"(supported: {cls.schema_version})"
            )


Prediction: TypeAlias = Mapping[str, Result]
"""Named outputs of one model for one observation, e.g. ``{"pose": KeypointsResult(...)}``."""

RESULT_KINDS: Registry[type[Result]] = Registry("result kind")

R = TypeVar("R", bound=type[Result])


def register_result_kind(cls: R) -> R:
    """Class decorator registering a result kind under ``cls.kind``."""
    RESULT_KINDS.add(cls.kind, cls)
    return cls


def result_from_dict(data: Mapping[str, Any]) -> Result:
    """Rebuild any registered result kind from its serialized form."""
    kind = data.get("kind")
    if not isinstance(kind, str):
        raise ContractViolation("serialized result has no 'kind'")
    try:
        cls = RESULT_KINDS.get(kind)
    except ConfigError as exc:
        raise ContractViolation(str(exc)) from None
    return cls.from_dict(data)


# ------------------------------------------------------------------ validation helpers


def _array(value: Any, dtype: DTypeLike, where: str) -> NDArray[Any]:
    try:
        return np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ContractViolation(f"{where}: cannot convert to {np.dtype(dtype)}: {exc}") from None


def _shape(array: NDArray[Any], shape: tuple[int | None, ...], where: str) -> None:
    ok = array.ndim == len(shape) and all(
        e is None or a == e for a, e in zip(array.shape, shape, strict=True)
    )
    if not ok:
        expected = "(" + ", ".join("*" if e is None else str(e) for e in shape) + ")"
        raise ContractViolation(f"{where}: shape {array.shape} does not match {expected}")


def _finite(array: NDArray[Any], where: str) -> None:
    if not np.all(np.isfinite(array)):
        raise ContractViolation(f"{where}: contains NaN or Inf")


def _unit_interval(array: NDArray[Any], where: str) -> None:
    _finite(array, where)
    if array.size and (array.min() < 0.0 or array.max() > 1.0):
        raise ContractViolation(f"{where}: values must lie in [0, 1]")


def _timestamp_to_dict(t: Timestamp) -> dict[str, Any]:
    return {"t_ns": t.t_ns, "clock": t.clock}


def _timestamp_from_dict(data: Mapping[str, Any]) -> Timestamp:
    return Timestamp(t_ns=int(data["t_ns"]), clock=str(data["clock"]))


# ------------------------------------------------------------------ standard kinds


@register_result_kind
@dataclass(frozen=True, kw_only=True, eq=False)
class DetectionsResult(Result):
    """Object detections on one image stream.

    Attributes:
        stream: Image stream the boxes refer to.
        boxes: ``(N, 4)`` float32 ``x1, y1, x2, y2`` in original-frame pixels.
        scores: ``(N,)`` float32 in ``[0, 1]``.
        class_ids: ``(N,)`` int32.
        labels: Optional class id → name mapping.
    """

    kind: ClassVar[str] = "detections"

    stream: str
    boxes: NDArray[np.float32]
    scores: NDArray[np.float32]
    class_ids: NDArray[np.int32]
    labels: Mapping[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.stream:
            raise ContractViolation("detections: stream must not be empty")
        boxes = _array(self.boxes, np.float32, "detections.boxes")
        scores = _array(self.scores, np.float32, "detections.scores")
        class_ids = _array(self.class_ids, np.int32, "detections.class_ids")
        n = boxes.shape[0] if boxes.ndim == 2 else -1
        _shape(boxes, (None, 4), "detections.boxes")
        _shape(scores, (n,), "detections.scores")
        _shape(class_ids, (n,), "detections.class_ids")
        _finite(boxes, "detections.boxes")
        _unit_interval(scores, "detections.scores")
        object.__setattr__(self, "boxes", freeze_array(boxes))
        object.__setattr__(self, "scores", freeze_array(scores))
        object.__setattr__(self, "class_ids", freeze_array(class_ids))
        object.__setattr__(self, "labels", MappingProxyType(dict(self.labels)))

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @classmethod
    def empty(cls, stream: str, labels: Mapping[int, str] | None = None) -> Self:
        """A result with no detections."""
        return cls(
            stream=stream,
            boxes=np.zeros((0, 4), np.float32),
            scores=np.zeros(0, np.float32),
            class_ids=np.zeros(0, np.int32),
            labels=labels or {},
        )

    def select(self, index: NDArray[np.bool_] | NDArray[np.intp]) -> Self:
        """Subset by boolean mask or integer indices (used by guardrails to refine results)."""
        return type(self)(
            stream=self.stream,
            boxes=self.boxes[index],
            scores=self.scores[index],
            class_ids=self.class_ids[index],
            labels=self.labels,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            **self._header(),
            "stream": self.stream,
            "boxes": self.boxes.tolist(),
            "scores": self.scores.tolist(),
            "class_ids": self.class_ids.tolist(),
            "labels": {str(k): v for k, v in self.labels.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        cls._check_header(data)
        return cls(
            stream=data["stream"],
            boxes=np.asarray(data["boxes"], np.float32).reshape(-1, 4),
            scores=np.asarray(data["scores"], np.float32),
            class_ids=np.asarray(data["class_ids"], np.int32),
            labels={int(k): v for k, v in data.get("labels", {}).items()},
        )


@register_result_kind
@dataclass(frozen=True, kw_only=True, eq=False)
class KeypointsResult(Result):
    """Keypoints of N instances (e.g. human pose) on one image stream.

    Attributes:
        stream: Image stream the coordinates refer to.
        skeleton: Registered skeleton name; K must match it.
        boxes: ``(N, 4)`` float32 instance boxes in original-frame pixels.
        box_scores: ``(N,)`` float32 in ``[0, 1]``.
        points: ``(N, K, 2)`` float32 ``x, y`` in original-frame pixels; finite even where invalid.
        point_scores: ``(N, K)`` float32 in ``[0, 1]``.
        valid: ``(N, K)`` bool — False marks an unknown keypoint. Unknown is never encoded as NaN,
            because NaN is reserved as a numeric-failure signal.
    """

    kind: ClassVar[str] = "keypoints"

    stream: str
    skeleton: str
    boxes: NDArray[np.float32]
    box_scores: NDArray[np.float32]
    points: NDArray[np.float32]
    point_scores: NDArray[np.float32]
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        if not self.stream:
            raise ContractViolation("keypoints: stream must not be empty")
        try:
            k = SKELETONS.get(self.skeleton).num_keypoints
        except ConfigError as exc:
            raise ContractViolation(f"keypoints: {exc}") from None
        boxes = _array(self.boxes, np.float32, "keypoints.boxes")
        box_scores = _array(self.box_scores, np.float32, "keypoints.box_scores")
        points = _array(self.points, np.float32, "keypoints.points")
        point_scores = _array(self.point_scores, np.float32, "keypoints.point_scores")
        valid = _array(self.valid, np.bool_, "keypoints.valid")
        n = boxes.shape[0] if boxes.ndim == 2 else -1
        _shape(boxes, (None, 4), "keypoints.boxes")
        _shape(box_scores, (n,), "keypoints.box_scores")
        _shape(points, (n, k, 2), "keypoints.points")
        _shape(point_scores, (n, k), "keypoints.point_scores")
        _shape(valid, (n, k), "keypoints.valid")
        _finite(boxes, "keypoints.boxes")
        _finite(points, "keypoints.points")
        _unit_interval(box_scores, "keypoints.box_scores")
        _unit_interval(point_scores, "keypoints.point_scores")
        for name, value in (
            ("boxes", boxes),
            ("box_scores", box_scores),
            ("points", points),
            ("point_scores", point_scores),
            ("valid", valid),
        ):
            object.__setattr__(self, name, freeze_array(value))

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @property
    def num_keypoints(self) -> int:
        """Keypoints per instance (K)."""
        return int(self.points.shape[1])

    def select(self, index: NDArray[np.bool_] | NDArray[np.intp]) -> Self:
        """Subset instances by boolean mask or integer indices."""
        return type(self)(
            stream=self.stream,
            skeleton=self.skeleton,
            boxes=self.boxes[index],
            box_scores=self.box_scores[index],
            points=self.points[index],
            point_scores=self.point_scores[index],
            valid=self.valid[index],
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            **self._header(),
            "stream": self.stream,
            "skeleton": self.skeleton,
            "boxes": self.boxes.tolist(),
            "box_scores": self.box_scores.tolist(),
            "points": self.points.tolist(),
            "point_scores": self.point_scores.tolist(),
            "valid": self.valid.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        cls._check_header(data)
        k = SKELETONS.get(data["skeleton"]).num_keypoints
        return cls(
            stream=data["stream"],
            skeleton=data["skeleton"],
            boxes=np.asarray(data["boxes"], np.float32).reshape(-1, 4),
            box_scores=np.asarray(data["box_scores"], np.float32),
            points=np.asarray(data["points"], np.float32).reshape(-1, k, 2),
            point_scores=np.asarray(data["point_scores"], np.float32).reshape(-1, k),
            valid=np.asarray(data["valid"], np.bool_).reshape(-1, k),
        )


@register_result_kind
@dataclass(frozen=True, kw_only=True, eq=False)
class RegressionResult(Result):
    """Named continuous outputs with units (e.g. ball speed, depth statistics).

    Attributes:
        values: Name → finite float64 array (scalars are 0-d arrays).
        units: Name → unit string; every value needs a unit.
    """

    kind: ClassVar[str] = "regression"

    values: Mapping[str, NDArray[np.float64]]
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.values:
            raise ContractViolation("regression: at least one value is required")
        if set(self.values) != set(self.units):
            raise ContractViolation("regression: every value needs exactly one unit")
        frozen: dict[str, NDArray[np.float64]] = {}
        for name, value in self.values.items():
            array = _array(value, np.float64, f"regression.values[{name!r}]")
            _finite(array, f"regression.values[{name!r}]")
            frozen[name] = freeze_array(array)
        object.__setattr__(self, "values", MappingProxyType(frozen))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            **self._header(),
            "values": {k: v.tolist() for k, v in self.values.items()},
            "units": dict(self.units),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        cls._check_header(data)
        return cls(
            values={k: np.asarray(v, np.float64) for k, v in data["values"].items()},
            units=data["units"],
        )


@register_result_kind
@dataclass(frozen=True, kw_only=True, eq=False)
class TracksResult(Result):
    """Identities of the N items of another output in the same record (ADR-0002).

    Entry ``i`` belongs to item ``i`` of ``source_output`` (a person of a keypoints result, a box of
    a detections result); the analyze stage checks that both have the same length.

    Attributes:
        source_output: Named output whose items the ids refer to.
        track_ids: ``(N,)`` int64; ``-1`` marks an item the tracker does not follow. Ids ``>= 0``
            are unique within the frame and stable across frames.
        hits: ``(N,)`` int64, frames in which the track was matched so far (0 for untracked items).
        confirmed: ``(N,)`` bool, the track has been seen often enough to be trusted.
    """

    kind: ClassVar[str] = "tracks"

    source_output: str
    track_ids: NDArray[np.int64]
    hits: NDArray[np.int64]
    confirmed: NDArray[np.bool_]

    def __post_init__(self) -> None:
        if not self.source_output:
            raise ContractViolation("tracks: source_output must not be empty")
        ids = _array(self.track_ids, np.int64, "tracks.track_ids")
        hits = _array(self.hits, np.int64, "tracks.hits")
        confirmed = _array(self.confirmed, np.bool_, "tracks.confirmed")
        n = ids.shape[0] if ids.ndim == 1 else -1
        _shape(ids, (None,), "tracks.track_ids")
        _shape(hits, (n,), "tracks.hits")
        _shape(confirmed, (n,), "tracks.confirmed")
        if ids.size and ids.min() < -1:
            raise ContractViolation("tracks.track_ids: ids must be >= -1")
        followed = ids[ids >= 0]
        if np.unique(followed).size != followed.size:
            raise ContractViolation("tracks.track_ids: an id appears twice in one frame")
        if hits.size and hits.min() < 0:
            raise ContractViolation("tracks.hits: must be >= 0")
        if np.any(confirmed & (ids < 0)):
            raise ContractViolation("tracks.confirmed: an untracked item cannot be confirmed")
        object.__setattr__(self, "track_ids", freeze_array(ids))
        object.__setattr__(self, "hits", freeze_array(hits))
        object.__setattr__(self, "confirmed", freeze_array(confirmed))

    def __len__(self) -> int:
        return int(self.track_ids.shape[0])

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            **self._header(),
            "source_output": self.source_output,
            "track_ids": self.track_ids.tolist(),
            "hits": self.hits.tolist(),
            "confirmed": self.confirmed.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        cls._check_header(data)
        return cls(
            source_output=data["source_output"],
            track_ids=np.asarray(data["track_ids"], np.int64).reshape(-1),
            hits=np.asarray(data["hits"], np.int64).reshape(-1),
            confirmed=np.asarray(data["confirmed"], np.bool_).reshape(-1),
        )


@dataclass(frozen=True, kw_only=True)
class Event:
    """A phase with a duration (a jump, a swing, a contact) and its measurements (ADR-0002).

    Attributes:
        event_type: What happened, e.g. ``"jump"``.
        track_id: Track the event belongs to; ``-1`` for an event of no tracked item.
        t_start: When the phase began (the time it describes, not when it was emitted, P3).
        t_end: When it ended; same clock, not before ``t_start``.
        values: Measurement name → finite value.
        units: Measurement name → unit; every value needs one.
        uncertainty: Measurement name → non-negative standard uncertainty, in the value's unit.
            Optional per value; a missing entry means "not estimated", never "exact".
    """

    event_type: str
    track_id: int
    t_start: Timestamp
    t_end: Timestamp
    values: Mapping[str, float] = field(default_factory=dict)
    units: Mapping[str, str] = field(default_factory=dict)
    uncertainty: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_type:
            raise ContractViolation("event: event_type must not be empty")
        if self.track_id < -1:
            raise ContractViolation("event: track_id must be >= -1")
        if self.t_end.seconds_since(self.t_start) < 0:
            raise ContractViolation("event: t_end is before t_start")
        if set(self.values) != set(self.units):
            raise ContractViolation("event: every value needs exactly one unit")
        if not set(self.uncertainty) <= set(self.values):
            raise ContractViolation("event: uncertainty given for a value that does not exist")
        values = {k: float(v) for k, v in self.values.items()}
        uncertainty = {k: float(v) for k, v in self.uncertainty.items()}
        if not all(np.isfinite(v) for v in (*values.values(), *uncertainty.values())):
            raise ContractViolation("event: values and uncertainties must be finite")
        if any(u < 0 for u in uncertainty.values()):
            raise ContractViolation("event: uncertainty must be >= 0")
        object.__setattr__(self, "values", MappingProxyType(values))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "uncertainty", MappingProxyType(uncertainty))

    @property
    def duration_s(self) -> float:
        """Seconds from start to end."""
        return self.t_end.seconds_since(self.t_start)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            "event_type": self.event_type,
            "track_id": self.track_id,
            "t_start": _timestamp_to_dict(self.t_start),
            "t_end": _timestamp_to_dict(self.t_end),
            "values": dict(self.values),
            "units": dict(self.units),
            "uncertainty": dict(self.uncertainty),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            event_type=data["event_type"],
            track_id=int(data["track_id"]),
            t_start=_timestamp_from_dict(data["t_start"]),
            t_end=_timestamp_from_dict(data["t_end"]),
            values=data["values"],
            units=data["units"],
            uncertainty=data.get("uncertainty", {}),
        )


@register_result_kind
@dataclass(frozen=True, kw_only=True, eq=False)
class EventsResult(Result):
    """Events completed at this observation (usually none). Events are emitted once, when known.

    Attributes:
        events: The completed events, in emission order.
    """

    kind: ClassVar[str] = "events"

    events: tuple[Event, ...] = ()

    def __post_init__(self) -> None:
        events = tuple(self.events)
        if not all(isinstance(e, Event) for e in events):
            raise ContractViolation("events: every item must be an Event")
        object.__setattr__(self, "events", events)

    def __len__(self) -> int:
        return len(self.events)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {**self._header(), "events": [e.to_dict() for e in self.events]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        cls._check_header(data)
        return cls(events=tuple(Event.from_dict(e) for e in data["events"]))


FinishReason = Literal["stop", "length", "timeout", "error"]


@register_result_kind
@dataclass(frozen=True, kw_only=True, eq=False)
class TextResult(Result):
    """Generated text (VLM / VLA rationale), optionally with structured JSON-mode content.

    Attributes:
        text: Generated text.
        structured: Parsed structured output, subject to schema validation by guardrails.
        finish_reason: Why generation stopped.
    """

    kind: ClassVar[str] = "text"

    text: str
    finish_reason: FinishReason
    structured: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.finish_reason not in get_args(FinishReason):
            raise ContractViolation(f"text: unknown finish_reason {self.finish_reason!r}")
        if self.structured is not None:
            object.__setattr__(self, "structured", MappingProxyType(dict(self.structured)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            **self._header(),
            "text": self.text,
            "finish_reason": self.finish_reason,
            "structured": None if self.structured is None else dict(self.structured),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        cls._check_header(data)
        return cls(
            text=data["text"], finish_reason=data["finish_reason"], structured=data["structured"]
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class ActionSpace:
    """An action space declared by a robot or simulator configuration (principle P2).

    Attributes:
        name: Space name, e.g. ``"joint_position"``.
        dim: Number of action dimensions D.
        low: ``(D,)`` lower limits.
        high: ``(D,)`` upper limits.
        units: One unit per dimension.
        max_rate: Optional ``(D,)`` per-second rate limits.
    """

    name: str
    dim: int
    low: NDArray[np.float64]
    high: NDArray[np.float64]
    units: tuple[str, ...]
    max_rate: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ContractViolation("action space name must not be empty")
        if self.dim < 1:
            raise ContractViolation(f"action space {self.name!r}: dim must be >= 1")
        low = _array(self.low, np.float64, f"{self.name}.low")
        high = _array(self.high, np.float64, f"{self.name}.high")
        _shape(low, (self.dim,), f"{self.name}.low")
        _shape(high, (self.dim,), f"{self.name}.high")
        _finite(low, f"{self.name}.low")
        _finite(high, f"{self.name}.high")
        if np.any(low > high):
            raise ContractViolation(f"action space {self.name!r}: low > high")
        if len(self.units) != self.dim:
            raise ContractViolation(f"action space {self.name!r}: need {self.dim} units")
        object.__setattr__(self, "low", freeze_array(low))
        object.__setattr__(self, "high", freeze_array(high))
        if self.max_rate is not None:
            rate = _array(self.max_rate, np.float64, f"{self.name}.max_rate")
            _shape(rate, (self.dim,), f"{self.name}.max_rate")
            _finite(rate, f"{self.name}.max_rate")
            if np.any(rate <= 0):
                raise ContractViolation(f"action space {self.name!r}: max_rate must be positive")
            object.__setattr__(self, "max_rate", freeze_array(rate))

    def contains(self, values: NDArray[Any]) -> bool:
        """True if every row of ``values`` (``(H, D)``) lies within the limits."""
        return bool(np.all((values >= self.low) & (values <= self.high)))

    def clip(self, values: NDArray[Any]) -> NDArray[np.float64]:
        """Clamp ``values`` (``(H, D)``) to the limits."""
        return np.clip(np.asarray(values, np.float64), self.low, self.high)


@register_result_kind
@dataclass(frozen=True, kw_only=True, eq=False)
class ActionResult(Result):
    """An action chunk proposed by a policy model (VLA). Never executed without an action shield.

    Attributes:
        space: Name of the :class:`ActionSpace`; D is checked against it by the shield at assembly
            / run time.
        values: ``(H, D)`` float32, H >= 1 steps.
        t: Time the first step applies to.
        dt: Seconds between steps.
    """

    kind: ClassVar[str] = "action"

    space: str
    values: NDArray[np.float32]
    t: Timestamp
    dt: float

    def __post_init__(self) -> None:
        if not self.space:
            raise ContractViolation("action: space must not be empty")
        values = _array(self.values, np.float32, "action.values")
        _shape(values, (None, None), "action.values")
        if values.shape[0] < 1 or values.shape[1] < 1:
            raise ContractViolation(
                f"action.values: need at least one step and one dim, got {values.shape}"
            )
        _finite(values, "action.values")
        if not self.dt > 0:
            raise ContractViolation(f"action: dt must be positive, got {self.dt}")
        object.__setattr__(self, "values", freeze_array(values))

    @property
    def horizon(self) -> int:
        """Number of steps H."""
        return int(self.values.shape[0])

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            **self._header(),
            "space": self.space,
            "values": self.values.tolist(),
            "t": _timestamp_to_dict(self.t),
            "dt": self.dt,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild from :meth:`to_dict` output."""
        cls._check_header(data)
        return cls(
            space=data["space"],
            values=np.asarray(data["values"], np.float32),
            t=_timestamp_from_dict(data["t"]),
            dt=float(data["dt"]),
        )

"""Data that crosses module boundaries. Standard library and numpy only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from visionarch_trial.shared.errors import InvalidInputError

Array = NDArray[Any]
Params = Mapping[str, Any]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidInputError(message)


def _frozen_map(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


def _frozen_array(value: Array, *, finite: bool = True) -> Array:
    """A read-only view, not a copy: whoever hands an array over stops writing to it."""
    view = np.asarray(value).view()
    if finite and view.dtype.kind == "f":
        _require(bool(np.all(np.isfinite(view))), "NaN or infinity in an array")
    view.setflags(write=False)
    return view


# --- Time ---------------------------------------------------------------------------------


class Clock(StrEnum):
    """What a timestamp is measured against. Only equal clocks can be compared."""

    MEDIA = "media"
    MONO = "mono"
    UTC = "utc"
    SIM = "sim"


@dataclass(frozen=True, slots=True)
class Timestamp:
    """An instant in integer nanoseconds of one clock."""

    t_ns: int
    clock: Clock

    def seconds_since(self, earlier: Timestamp) -> float:
        """Elapsed seconds; both instants must be of the same clock."""
        _require(self.clock == earlier.clock, f"clocks differ: {self.clock}, {earlier.clock}")
        return (self.t_ns - earlier.t_ns) / 1e9


# --- Observation --------------------------------------------------------------------------


class StreamKind(StrEnum):
    """Canonical layouts; an adapter converts to them."""

    IMAGE = "image"  # H x W x 3, RGB, uint8
    DEPTH = "depth"  # H x W, float32, metres, 0 = unknown
    POINTS = "points"  # N x 3, float32, metres, in frame_id
    VECTOR = "vector"  # D, float64, one name and SI unit per entry
    TEXT = "text"


@dataclass(frozen=True, slots=True, eq=False)
class Stream:
    """One input signal: camera image, depth map, joint states, instruction, ..."""

    kind: StreamKind
    t: Timestamp
    data: Array | str
    frame_id: str = ""
    names: tuple[str, ...] = ()
    intrinsics: Array | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.data, str) == (self.kind is StreamKind.TEXT), "text or array")
        if isinstance(self.data, str):
            return
        shape = {
            StreamKind.IMAGE: self.data.ndim == 3 and self.data.shape[-1] == 3,
            StreamKind.DEPTH: self.data.ndim == 2,
            StreamKind.POINTS: self.data.ndim == 2 and self.data.shape[-1] == 3,
            StreamKind.VECTOR: self.data.ndim == 1 and len(self.names) == self.data.size,
        }[self.kind]
        _require(shape, f"{self.kind} has shape {self.data.shape}")
        object.__setattr__(self, "data", _frozen_array(self.data))


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    """Everything sensed for one step; seq increases strictly within a source."""

    source_id: str
    seq: int
    t: Timestamp
    streams: Mapping[str, Stream]

    def __post_init__(self) -> None:
        _require(bool(self.source_id) and self.seq >= 0, "source_id and seq >= 0 are required")
        _require(bool(self.streams), "an observation needs at least one stream")
        object.__setattr__(self, "streams", _frozen_map(self.streams))


# --- Prediction and state -----------------------------------------------------------------

# Required arrays per head kind. N items, K keypoints, C classes, D values, T steps.
HEAD_SCHEMAS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "boxes": ("xyxy_px", "score", "class_id"),
        "masks": ("mask", "score", "class_id"),
        "keypoints": ("xy_px", "score"),
        "keypoints_3d": ("xyz_m", "score"),
        "classes": ("score",),
        "dense": ("values",),
        "vector": ("values",),
        "tokens": ("token_id",),
    }
)


@dataclass(frozen=True, slots=True, eq=False)
class Uncertainty:
    """Spread of a head's main array, in its own unit."""

    kind: str  # "std", "entropy", or "disagreement"
    values: Array
    calibrated: bool = False

    def __post_init__(self) -> None:
        _require(self.kind in {"std", "entropy", "disagreement"}, f"unknown kind {self.kind!r}")
        object.__setattr__(self, "values", _frozen_array(self.values))
        _require(bool(np.all(self.values >= 0)), "uncertainty must be >= 0")


@dataclass(frozen=True, slots=True, eq=False)
class Head:
    """One named output: arrays of a known kind, with optional uncertainty."""

    kind: str
    arrays: Mapping[str, Array]
    uncertainty: Uncertainty | None = None
    frame_id: str = ""
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        required = HEAD_SCHEMAS.get(self.kind)
        _require(required is not None or "." in self.kind, f"unknown head kind {self.kind!r}")
        missing = set(required or ()) - set(self.arrays)
        _require(not missing, f"{self.kind} misses {sorted(missing)}")
        frozen = {name: _frozen_array(value) for name, value in self.arrays.items()}
        object.__setattr__(self, "arrays", MappingProxyType(frozen))


@dataclass(frozen=True, slots=True, eq=False)
class Prediction:
    """Named heads of one model, or of several combined ones, for one observation."""

    model_id: str
    source_id: str
    seq: int
    t: Timestamp
    heads: Mapping[str, Head]
    members: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "heads", _frozen_map(self.heads))


@dataclass(frozen=True, slots=True, eq=False)
class State:
    """Estimated (horizon 0) or predicted (horizon > 0) state of the world."""

    t: Timestamp
    values: Mapping[str, Head]
    horizon_s: float = 0.0
    model_id: str = ""

    def __post_init__(self) -> None:
        _require(self.horizon_s >= 0, "horizon_s must be >= 0")
        object.__setattr__(self, "values", _frozen_map(self.values))


@dataclass(frozen=True, slots=True)
class Event:
    """Something that happened between two instants, with named measurements."""

    name: str
    t_start: Timestamp
    t_end: Timestamp
    subject: str = ""
    values: Mapping[str, float] = field(default_factory=dict)


# --- Verdict and action -------------------------------------------------------------------


class Level(StrEnum):
    """Judgement of a result that exists."""

    ACCEPT = "accept"
    FLAG = "flag"
    REJECT = "reject"


@dataclass(frozen=True, slots=True)
class Verdict:
    """One judgement; everything except ACCEPT states a reason."""

    level: Level
    rule: str
    target: str
    reason: str = ""

    def __post_init__(self) -> None:
        _require(self.level is Level.ACCEPT or bool(self.reason), "a reason is required")


@dataclass(frozen=True, slots=True, eq=False)
class ActionSpace:
    """Limits of one actuator group; one entry per dimension, SI units."""

    name: str
    names: tuple[str, ...]
    units: tuple[str, ...]
    low: Array
    high: Array
    max_rate_per_s: Array

    def __post_init__(self) -> None:
        sizes = {len(self.names), len(self.units), len(self.low), len(self.high)}
        _require(sizes == {len(self.max_rate_per_s)}, "one limit per dimension")
        _require(bool(np.all(self.low < self.high)), "low must be below high")


@dataclass(frozen=True, slots=True, eq=False)
class Action:
    """Proposed commands: T steps of D values, valid for a limited time. Never executed as is."""

    space: str
    t: Timestamp
    values: Array
    step_s: float
    valid_s: float

    def __post_init__(self) -> None:
        _require(self.values.ndim == 2 and len(self.values) > 0, "values must be T x D")
        _require(self.step_s > 0 and self.valid_s > 0, "step_s and valid_s must be > 0")
        # Not checked for NaN here: the shield turns a bad proposal into a REJECT verdict.
        object.__setattr__(self, "values", _frozen_array(self.values, finite=False))


# --- Artifacts of the lifecycle -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FileRef:
    """A file by location and content."""

    uri: str
    sha256: str
    size_bytes: int


class License(StrEnum):
    """Rights to data and weights; UNKNOWN is treated as PRIVATE."""

    OPEN = "open"
    PRIVATE = "private"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class StreamSpec:
    """What a model needs from one stream."""

    name: str
    kind: StreamKind
    shape: tuple[int | None, ...] = ()


@dataclass(frozen=True, slots=True)
class HeadSpec:
    """What a model promises for one head."""

    name: str
    kind: str
    labels: tuple[str, ...] = ()
    params: Params = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Model definition: a backbone, its heads, and where its weights come from."""

    name: str
    backbone: str
    inputs: tuple[StreamSpec, ...]
    heads: tuple[HeadSpec, ...]
    weights: FileRef | None = None
    weights_license: License = License.UNKNOWN
    params: Params = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Sample:
    """One recording or image. Samples of one group never fall into different splits."""

    sample_id: str
    group_id: str
    files: tuple[FileRef, ...]
    license: License = License.UNKNOWN
    remote_allowed: bool = False
    rights_note: str = ""


@dataclass(frozen=True, slots=True)
class Label:
    """Ground truth of one head at one step of a sample."""

    sample_id: str
    seq: int
    head: str
    value: Head
    origin: str  # "human:<id>" or "model:<model_id>"


@dataclass(frozen=True, slots=True)
class DatasetVersion:
    """An immutable set of samples, labels, and splits."""

    name: str
    version: str
    samples: tuple[Sample, ...]
    labels: tuple[Label, ...]
    splits: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class RunRecord:
    """How something was produced. Every artifact and report points to one."""

    run_id: str
    kind: str
    config_sha256: str
    code_version: str
    environment: Mapping[str, str]
    inputs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """A finished model: files, the format they are in, its definition, and its origin."""

    name: str
    version: str
    spec: ModelSpec
    format: str  # "torch", "onnx", ...
    precision: str  # "fp32", "fp16", "int8"
    files: tuple[FileRef, ...]
    run: RunRecord
    license: License  # the strictest of its data and its pretrained weights
    license_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Measured numbers with the conditions they hold under."""

    subject: str
    dataset: str
    metrics: Mapping[str, float]
    conditions: Mapping[str, str]
    run: RunRecord


# --- One step of a run --------------------------------------------------------------------


class StepStatus(StrEnum):
    """Whether a step carries a fresh prediction."""

    NEW = "new"
    HELD = "held"  # an earlier prediction, reused under the fallback plan
    MISSING = "missing"  # no usable prediction


@dataclass(frozen=True, slots=True, eq=False)
class Step:
    """An observation with its checked prediction. A held prediction keeps its own time."""

    observation: Observation
    status: StepStatus
    prediction: Prediction | None = None
    verdicts: tuple[Verdict, ...] = ()

    def __post_init__(self) -> None:
        missing = self.status is StepStatus.MISSING
        _require(missing == (self.prediction is None), "only a MISSING step has no prediction")


class Reaction(StrEnum):
    """What to do after an error."""

    RETRY = "retry"
    SWITCH = "switch"
    HOLD = "hold"
    MISS = "miss"
    STOP = "stop"


@dataclass(frozen=True, slots=True, eq=False)
class Decision:
    """What reasoning concluded from one step."""

    state: State | None = None
    events: tuple[Event, ...] = ()
    proposal: Action | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ShieldedAction:
    """The only thing an actuator accepts. command is None when the proposal was rejected."""

    command: Action | None
    verdicts: tuple[Verdict, ...]

    def __post_init__(self) -> None:
        rejected = any(v.level is Level.REJECT for v in self.verdicts)
        _require(rejected == (self.command is None), "a rejected action carries no command")


@dataclass(frozen=True, slots=True, eq=False)
class StepRecord:
    """Everything a sink stores about one step."""

    step: Step
    decision: Decision
    action: ShieldedAction | None
    seconds: Mapping[str, float]


# --- Shared because an adapter receives them; adapters never import modules -----------------


@dataclass(frozen=True, slots=True)
class ReviewItem:
    """One step worth a human look."""

    sample_id: str
    seq: int
    priority: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class Case:
    """A prediction beside the truth of the same step; None is a missed prediction."""

    prediction: Prediction | None
    truth: Mapping[str, Head]


@dataclass(frozen=True, slots=True)
class OptimizePlan:
    """Target precision and runtime format; params belong to the optimizer adapter."""

    precision: str
    format: str
    params: Params = field(default_factory=dict)

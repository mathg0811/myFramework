"""Fakes of external libraries, devices, and services. Deterministic, no I/O."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np

from visionarch_trial.shared.errors import DependencyFailureError
from visionarch_trial.shared.types import (
    Array,
    Case,
    Clock,
    Event,
    FileRef,
    Head,
    Label,
    ModelArtifact,
    Observation,
    OptimizePlan,
    ReviewItem,
    Sample,
    ShieldedAction,
    StepRecord,
    Stream,
    StreamKind,
    Timestamp,
    Uncertainty,
)

FRAME_NS = 33_366_667


def camera(source_id: str, seq: int, level: int = 100, clock: Clock = Clock.MEDIA) -> Observation:
    """A 64 x 48 grey image."""
    t = Timestamp(seq * FRAME_NS, clock)
    image = np.full((48, 64, 3), level, np.uint8)
    return Observation(source_id, seq, t, {"image": Stream(StreamKind.IMAGE, t, image)})


@dataclass
class ListSource:
    """Replays observations; counts how often it was closed."""

    source_id: str
    items: list[Observation]
    closed: int = 0

    def read(self) -> Observation | None:
        """Next item."""
        return self.items.pop(0) if self.items else None

    def close(self) -> None:
        """Count."""
        self.closed += 1


@dataclass
class ListSink:
    """Keeps records."""

    records: list[StepRecord] = field(default_factory=list)
    closing: tuple[Event, ...] | None = None

    def write(self, record: StepRecord) -> None:
        """Keep."""
        self.records.append(record)

    def close(self, events: tuple[Event, ...]) -> None:
        """Keep the last events."""
        self.closing = events


@dataclass
class Counts:
    """Metrics in memory."""

    counts: dict[str, int] = field(default_factory=dict)

    def count(self, name: str, labels: Mapping[str, str]) -> None:
        """Add one under 'name/label values'."""
        key = "/".join([name, *labels.values()])
        self.counts[key] = self.counts.get(key, 0) + 1

    def time(self, name: str, seconds: float) -> None:
        """Count the measurement."""
        self.count(f"time.{name}", {})


@dataclass
class Store:
    """File store in memory."""

    files: dict[str, bytes] = field(default_factory=dict)

    def save(self, name: str, content: bytes) -> FileRef:
        """Keep content."""
        self.files[name] = content
        return FileRef(name, hashlib.sha256(content).hexdigest(), len(content))

    def load(self, file: FileRef) -> bytes:
        """Read and verify."""
        content = self.files[file.uri]
        if hashlib.sha256(content).hexdigest() != file.sha256:
            raise DependencyFailureError(f"{file.uri} is corrupt")
        return content

    def put(self, uri: str) -> FileRef:
        """Pretend that the file exists."""
        return self.save(uri, uri.encode())


class Reader:
    """Three grey frames per sample."""

    def read(self, sample: Sample) -> Iterator[Observation]:
        """Frames."""
        return (camera(sample.sample_id, seq) for seq in range(3))


@dataclass
class Tracker:
    """Training log in memory."""

    rows: list[tuple[int, dict[str, float]]] = field(default_factory=list)

    def log(self, step: int, values: Mapping[str, float]) -> None:
        """Keep."""
        self.rows.append((step, dict(values)))


@dataclass
class LabelTool:
    """Labels every requested step with one box, at the second question."""

    asked: int = 0
    items: tuple[ReviewItem, ...] = ()

    def push(self, items: tuple[ReviewItem, ...]) -> str:
        """Accept."""
        self.items = items
        return "ticket-1"

    def pull(self, ticket: str) -> tuple[Label, ...] | None:
        """Open first, then done."""
        self.asked += 1
        if self.asked < 2:
            return None
        return tuple(Label(i.sample_id, i.seq, "person", one_box(), "human:a") for i in self.items)


@dataclass
class Cloud:
    """Training service that sees only the job document."""

    documents: list[str] = field(default_factory=list)
    result: ModelArtifact | None = None

    def submit(self, document: str) -> str:
        """Accept."""
        self.documents.append(document)
        return f"job-{len(self.documents)}"

    def fetch(self, ticket: str) -> ModelArtifact | None:
        """Whatever the test placed here."""
        return self.result


class Optimizer:
    """Pretends to quantize."""

    def optimize(
        self, artifact: ModelArtifact, plan: OptimizePlan, calibration: tuple[Observation, ...]
    ) -> tuple[FileRef, ...]:
        """One file named after the target."""
        content = json.dumps([artifact.files[0].sha256, plan.precision, len(calibration)]).encode()
        name = f"{artifact.name}.{plan.format}"
        return (FileRef(name, hashlib.sha256(content).hexdigest(), len(content)),)


def one_box(x: float = 10.0) -> Head:
    """A single person box."""
    arrays = {
        "xyxy_px": np.array([[x, 10.0, x + 10.0, 30.0]]),
        "score": np.array([0.9]),
        "class_id": np.array([0]),
    }
    return Head("boxes", arrays)


class CountMetric:
    """Mean number of boxes found per case."""

    def compute(self, cases: tuple[Case, ...]) -> dict[str, float]:
        """One number."""
        found = [len(c.prediction.heads["person"].arrays["score"]) for c in cases if c.prediction]
        return {"boxes_per_case": float(np.mean(found)) if found else 0.0}


@dataclass
class Runtime:
    """Executes a list of prepared outcomes, then repeats the last one."""

    outcomes: list[Mapping[str, Array] | Exception]
    calls: int = 0

    def run(self, tensors: Mapping[str, Array], timeout_s: float | None) -> Mapping[str, Array]:
        """Next outcome, repeated for every item of the batch."""
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        batch = len(tensors["x"])
        return {name: np.stack([value] * batch) for name, value in outcome.items()}


class ImageEncoder:
    """Shared encoding: mean colour of each image, with the image sizes as context."""

    def encode(self, observations: tuple[Observation, ...]) -> tuple[Mapping[str, Array], object]:
        """One row per observation."""
        images = [np.asarray(o.streams["image"].data) for o in observations]
        return {"x": np.array([i.mean() for i in images])}, [i.shape for i in images]


class PersonCodec(ImageEncoder):
    """Tensor 'boxes' (N x 5) to the head 'person'; 'ball' (1 x 5) if the model has it."""

    def decode(
        self, tensors: Mapping[str, Array], context: object
    ) -> tuple[Mapping[str, Head], ...]:
        """One dictionary per observation."""
        size = len(next(iter(tensors.values())))
        return tuple(
            {
                name: Head(
                    "boxes",
                    {
                        "xyxy_px": rows[index][:, :4],
                        "score": rows[index][:, 4],
                        "class_id": np.zeros(len(rows[index]), int),
                    },
                )
                for name, rows in tensors.items()
            }
            for index in range(size)
        )


class PoseCodec(ImageEncoder):
    """Tensor 'pose' (K x 2, relative to the crop) to pixels of the crop."""

    def decode(
        self, tensors: Mapping[str, Array], context: object
    ) -> tuple[Mapping[str, Head], ...]:
        """One row per crop."""
        assert isinstance(context, list)
        heads = []
        for relative, (height, width, _) in zip(tensors["pose"], context, strict=True):
            points = relative * np.array([width, height])
            spread = Uncertainty("std", np.full((1, len(points)), 2.0))
            arrays = {"xy_px": points[None], "score": np.ones((1, len(points)))}
            heads.append({"pose": Head("keypoints", arrays, spread)})
        return tuple(heads)


class MeanVector:
    """Mean of the values; the standard deviation is the disagreement."""

    def combine(self, heads: tuple[Head, ...]) -> Head:
        """One head."""
        values = np.stack([head.arrays["values"] for head in heads])
        spread = Uncertainty("disagreement", values.std(axis=0))
        return Head("vector", {"values": values.mean(axis=0)}, spread)


@dataclass
class CartSim:
    """One joint that moves to the commanded value; time is simulated."""

    x: float = 0.0
    seq: int = 0
    source_id: str = "sim"
    halted: int = 0
    commands: list[float] = field(default_factory=list)
    closed: int = 0
    steps: int = 50

    def now(self) -> Timestamp:
        """50 Hz."""
        return Timestamp(self.seq * 20_000_000, Clock.SIM)

    def read(self) -> Observation | None:
        """Joint position."""
        if self.seq >= self.steps:
            return None
        self.seq += 1
        stream = Stream(StreamKind.VECTOR, self.now(), np.array([self.x]), names=("joint_rad",))
        return Observation(self.source_id, self.seq, self.now(), {"joints": stream})

    def close(self) -> None:
        """Count."""
        self.closed += 1

    def position(self) -> Array:
        """Joint position."""
        return np.array([self.x])

    def apply(self, action: ShieldedAction) -> None:
        """Move at once to the first command."""
        assert action.command is not None
        self.x = float(action.command.values[0, 0])
        self.commands.append(self.x)

    def halt(self) -> None:
        """Stay."""
        self.halted += 1

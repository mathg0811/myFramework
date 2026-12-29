"""What the execution module needs from adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from visionarch_trial.shared.types import (
    Array,
    Event,
    Observation,
    Prediction,
    ShieldedAction,
    StepRecord,
    Timestamp,
)


class SourcePort(Protocol):
    """Where observations come from. Dropping late frames is the source's own decision."""

    @property
    def source_id(self) -> str:
        """Unique name of the stream."""
        ...

    def read(self) -> Observation | None:
        """The next observation, or None at a regular end. A broken input raises."""
        ...

    def close(self) -> None:
        """Release the device or file; may be called twice."""
        ...


class PredictPort(Protocol):
    """Any way to get a prediction: one model, a cascade, or an ensemble."""

    def __call__(self, observation: Observation, timeout_s: float | None, /) -> Prediction:
        """One prediction for one observation."""
        ...


class ActuatorPort(Protocol):
    """A robot or simulator."""

    def position(self) -> Array:
        """Present value of every dimension of the action space."""
        ...

    def now(self) -> Timestamp:
        """Present time on the clock of the observations."""
        ...

    def apply(self, action: ShieldedAction) -> None:
        """Execute the command."""
        ...

    def halt(self) -> None:
        """Enter the safe state. Must work at any time, also after an error."""
        ...


class SinkPort(Protocol):
    """Where results go: file, stream, viewer, or several of them."""

    def write(self, record: StepRecord) -> None:
        """Store one step."""
        ...

    def close(self, events: tuple[Event, ...]) -> None:
        """Store the last events and release resources."""
        ...


class MetricsPort(Protocol):
    """Counters and timings. Never raises: a failing exporter must not stop a run."""

    def count(self, name: str, labels: Mapping[str, str]) -> None:
        """Add one."""
        ...

    def time(self, name: str, seconds: float) -> None:
        """Record a duration."""
        ...

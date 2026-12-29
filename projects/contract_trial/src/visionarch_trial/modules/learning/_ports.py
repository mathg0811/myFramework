"""What the learning module needs from adapters."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Protocol

from visionarch_trial.shared.types import FileRef, ModelArtifact, Observation, Sample


class SampleReaderPort(Protocol):
    """Decodes samples into observations."""

    def read(self, sample: Sample) -> Iterator[Observation]:
        """Observations of one sample in order."""
        ...


class ArtifactStorePort(Protocol):
    """Stores model files."""

    def save(self, name: str, content: bytes) -> FileRef:
        """Store content under a name."""
        ...

    def load(self, file: FileRef) -> bytes:
        """Read content and verify its hash."""
        ...


class TrackerPort(Protocol):
    """Experiment tracking."""

    def log(self, step: int, values: Mapping[str, float]) -> None:
        """Record values of one training step."""
        ...


class RemoteTrainerPort(Protocol):
    """A training service on another machine."""

    def submit(self, document: str) -> str:
        """Start the job described by a TrainingJob document and return its ticket."""
        ...

    def fetch(self, ticket: str) -> ModelArtifact | None:
        """The finished artifact, or None while the job runs."""
        ...

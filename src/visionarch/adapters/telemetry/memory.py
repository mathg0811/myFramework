"""In-memory metrics: records every measurement for tests and short benchmark runs."""

from __future__ import annotations

import threading
from contextlib import AbstractContextManager
from dataclasses import dataclass, field

from visionarch.shared.core.metrics import SpanTimer


@dataclass(frozen=True, slots=True)
class Sample:
    """One recorded measurement."""

    kind: str
    name: str
    value: float
    tags: dict[str, str] = field(default_factory=dict)


class InMemoryMetrics:
    """Thread-safe :class:`~visionarch.shared.core.metrics.Metrics` that keeps every sample."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: list[Sample] = []

    def timing(self, name: str, seconds: float, **tags: str) -> None:
        """Record a duration."""
        self._add(Sample("timing", name, seconds, tags))

    def gauge(self, name: str, value: float, **tags: str) -> None:
        """Record a gauge value."""
        self._add(Sample("gauge", name, value, tags))

    def count(self, name: str, n: int = 1, **tags: str) -> None:
        """Record a counter increment."""
        self._add(Sample("count", name, float(n), tags))

    def span(self, name: str, **tags: str) -> AbstractContextManager[None]:
        """Time a block and record it as a timing."""
        return SpanTimer(self, name, dict(tags))

    @property
    def samples(self) -> tuple[Sample, ...]:
        """All samples recorded so far, in order."""
        with self._lock:
            return tuple(self._samples)

    def values(self, name: str) -> list[float]:
        """Values of every sample named ``name``."""
        return [s.value for s in self.samples if s.name == name]

    def _add(self, sample: Sample) -> None:
        with self._lock:
            self._samples.append(sample)

"""Metrics: the telemetry contract (`docs/ARCHITECTURE.md` §5.8).

``core`` owns only the contract and a no-op default. Implementations live in
``visionarch.adapters.telemetry`` and are injected by the pipeline, so every layer can report
measurements without depending on a telemetry implementation. Components take
``metrics: Metrics = NULL_METRICS`` as a keyword-only constructor argument.
"""

from __future__ import annotations

import time
from contextlib import AbstractContextManager, nullcontext
from types import TracebackType
from typing import Protocol, runtime_checkable


@runtime_checkable
class Metrics(Protocol):
    """Sink for measurements. Names are dotted and stable, e.g. ``stage.predict.latency_s``."""

    def timing(self, name: str, seconds: float, **tags: str) -> None:
        """Record a duration in seconds."""
        ...

    def gauge(self, name: str, value: float, **tags: str) -> None:
        """Record the current value of a quantity, e.g. VRAM in use."""
        ...

    def count(self, name: str, n: int = 1, **tags: str) -> None:
        """Increment a counter."""
        ...

    def span(self, name: str, **tags: str) -> AbstractContextManager[None]:
        """Time the enclosed block and record it with :meth:`timing`."""
        ...


class NullMetrics:
    """No-op metrics: the default, so components are testable in isolation."""

    def timing(self, name: str, seconds: float, **tags: str) -> None:
        """Discard a duration."""

    def gauge(self, name: str, value: float, **tags: str) -> None:
        """Discard a gauge value."""

    def count(self, name: str, n: int = 1, **tags: str) -> None:
        """Discard a counter increment."""

    def span(self, name: str, **tags: str) -> AbstractContextManager[None]:
        """Return a context manager that measures nothing."""
        return nullcontext()


NULL_METRICS: Metrics = NullMetrics()


class SpanTimer(AbstractContextManager[None]):
    """Time a block with a monotonic clock and report it to ``metrics.timing``.

    Metrics implementations can return it from :meth:`Metrics.span`. The duration is recorded even
    when the block raises, so failures stay visible in latency data.
    """

    def __init__(self, metrics: Metrics, name: str, tags: dict[str, str]) -> None:
        self._metrics = metrics
        self._name = name
        self._tags = tags
        self._start = 0.0

    def __enter__(self) -> None:
        self._start = time.perf_counter()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._metrics.timing(self._name, time.perf_counter() - self._start, **self._tags)

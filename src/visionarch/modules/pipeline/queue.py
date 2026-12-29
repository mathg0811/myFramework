"""Bounded queues with explicit backpressure policies (`docs/ARCHITECTURE.md` §3).

Every queue is bounded, so a fast producer can never grow memory without limit (risk R4). What
happens when a queue is full is an explicit policy, and every dropped item is counted (DP-4). All
blocking calls wake up regularly to check the runner's stop event, so a failed stage can never
deadlock the others.
"""

from __future__ import annotations

import queue
import threading
from enum import StrEnum
from typing import Final, Generic, TypeVar

from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.metrics import NULL_METRICS, Metrics

T = TypeVar("T")

_POLL_S: Final = 0.05


class QueuePolicy(StrEnum):
    """What ``put`` does when the queue is full."""

    BLOCK = "block"  # wait for space — lossless and deterministic (file input, D-004)
    DROP_OLDEST = "drop_oldest"  # discard the oldest queued item — freshest data wins (live input)
    DROP_NEWEST = "drop_newest"  # discard the incoming item


class EndOfStream:
    """Sentinel marking the end of the stream; never dropped."""

    def __repr__(self) -> str:
        return "END_OF_STREAM"


END_OF_STREAM: Final = EndOfStream()


class BoundedQueue(Generic[T]):
    """A bounded FIFO between two pipeline stages.

    Args:
        name: Queue name used in metric names (``queue.<name>.dropped``, ``queue.<name>.depth``).
        maxsize: Capacity (>= 1).
        stop: The runner's stop event; blocking calls give up when it is set.
        policy: Behaviour when full.
        metrics: Metrics sink.
    """

    def __init__(
        self,
        name: str,
        maxsize: int,
        stop: threading.Event,
        *,
        policy: QueuePolicy = QueuePolicy.BLOCK,
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if maxsize < 1:
            raise ConfigError(f"queue {name!r}: maxsize must be >= 1, got {maxsize}")
        self._name = name
        self._queue: queue.Queue[T | EndOfStream] = queue.Queue(maxsize)
        self._stop = stop
        self._policy = policy
        self._metrics = metrics
        self._lock = threading.Lock()
        self._dropped = 0

    @property
    def dropped(self) -> int:
        """Number of items discarded by the policy so far."""
        return self._dropped

    def put(self, item: T) -> bool:
        """Enqueue ``item`` according to the policy.

        Returns:
            True if the item was enqueued; False if it was dropped or the runner is stopping.
        """
        if self._policy is QueuePolicy.BLOCK:
            ok = self._put_blocking(item)
        elif self._policy is QueuePolicy.DROP_NEWEST:
            try:
                self._queue.put_nowait(item)
                ok = True
            except queue.Full:
                self._count_drop()
                ok = False
        else:
            ok = self._put_drop_oldest(item)
        self._metrics.gauge(f"queue.{self._name}.depth", float(self._queue.qsize()))
        return ok

    def put_end(self) -> None:
        """Enqueue the end-of-stream sentinel; it is never dropped."""
        self._put_blocking(END_OF_STREAM)

    def get(self) -> T | EndOfStream | None:
        """Next item, :data:`END_OF_STREAM`, or ``None`` if the runner is stopping."""
        while not self._stop.is_set():
            try:
                return self._queue.get(timeout=_POLL_S)
            except queue.Empty:
                continue
        return None

    def _put_blocking(self, item: T | EndOfStream) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=_POLL_S)
                return True
            except queue.Full:
                continue
        return False

    def _put_drop_oldest(self, item: T) -> bool:
        with self._lock:
            while True:
                try:
                    self._queue.put_nowait(item)
                    return True
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        self._count_drop()
                    except queue.Empty:  # pragma: no cover - consumer emptied it concurrently
                        pass

    def _count_drop(self) -> None:
        self._dropped += 1
        self._metrics.count(f"queue.{self._name}.dropped")

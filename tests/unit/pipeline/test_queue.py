from __future__ import annotations

import threading

import pytest

from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.modules.pipeline.queue import END_OF_STREAM, BoundedQueue, QueuePolicy
from visionarch.shared.core import ConfigError

pytestmark = pytest.mark.unit


def _queue(
    policy: QueuePolicy, size: int = 2, stop: threading.Event | None = None
) -> BoundedQueue[int]:
    return BoundedQueue(
        "q", size, stop or threading.Event(), policy=policy, metrics=InMemoryMetrics()
    )


def test_rejects_zero_capacity() -> None:
    with pytest.raises(ConfigError):
        BoundedQueue[int]("q", 0, threading.Event())


def test_fifo_and_end_of_stream() -> None:
    q = _queue(QueuePolicy.BLOCK, size=3)
    assert q.put(1) and q.put(2)
    q.put_end()
    assert [q.get(), q.get(), q.get()] == [1, 2, END_OF_STREAM]
    assert repr(END_OF_STREAM) == "END_OF_STREAM"


def test_drop_newest_counts_drops() -> None:
    metrics = InMemoryMetrics()
    q = BoundedQueue[int](
        "q", 2, threading.Event(), policy=QueuePolicy.DROP_NEWEST, metrics=metrics
    )
    assert [q.put(i) for i in range(4)] == [True, True, False, False]
    assert q.dropped == 2
    assert metrics.values("queue.q.dropped") == [1.0, 1.0]
    assert [q.get(), q.get()] == [0, 1]


def test_drop_oldest_keeps_freshest() -> None:
    q = _queue(QueuePolicy.DROP_OLDEST, size=2)
    assert all(q.put(i) for i in range(4))
    assert q.dropped == 2
    assert [q.get(), q.get()] == [2, 3]


def test_end_of_stream_is_never_dropped() -> None:
    q = _queue(QueuePolicy.DROP_NEWEST, size=1)
    q.put(1)
    stopper = threading.Timer(0.2, lambda: q.get())  # consumer frees space later
    stopper.start()
    q.put_end()
    stopper.join()
    assert q.get() is END_OF_STREAM


def test_blocking_calls_give_up_when_stopped() -> None:
    stop = threading.Event()
    q = _queue(QueuePolicy.BLOCK, size=1, stop=stop)
    q.put(1)
    threading.Timer(0.1, stop.set).start()
    assert q.put(2) is False  # would block forever without the stop event
    assert q.get() is None  # stopped: no item is returned

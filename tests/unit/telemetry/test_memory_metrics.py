from __future__ import annotations

import threading

import pytest

from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.shared.core import Metrics

pytestmark = pytest.mark.unit


def test_records_all_kinds() -> None:
    metrics = InMemoryMetrics()
    assert isinstance(metrics, Metrics)
    metrics.timing("t", 0.5, stage="infer")
    metrics.gauge("g", 3.0)
    metrics.count("c", 2)
    with metrics.span("s"):
        pass
    assert [s.kind for s in metrics.samples] == ["timing", "gauge", "count", "timing"]
    assert metrics.values("c") == [2.0]
    assert metrics.samples[0].tags == {"stage": "infer"}


def test_thread_safe() -> None:
    metrics = InMemoryMetrics()

    def work() -> None:
        for _ in range(500):
            metrics.count("n")

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(metrics.values("n")) == 4000


def test_testing_doubles_round_trip() -> None:
    from visionarch.apps.testing import MemorySink

    sink = MemorySink()
    sink.close()
    assert sink.flushed and sink.closed

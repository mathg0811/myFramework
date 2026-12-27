"""Shared contract suites for observation sources and result sinks (DP-8).

A new source joins by adding a factory to ``SOURCE_FACTORIES``; a new sink to ``SINK_FACTORIES``.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from visionarch.adapters.io.sinks.jsonl import JsonLinesSink
from visionarch.adapters.io.sources.synthetic import SyntheticSource
from visionarch.adapters.io.sources.video_file import VideoFileSource
from visionarch.apps.testing import MemorySink
from visionarch.shared.core import (
    DetectionsResult,
    Observation,
    ObservationSource,
    ResultRecord,
    ResultSink,
    SourceError,
    Timestamp,
    Verdict,
    VerdictLevel,
    result_from_dict,
)

pytestmark = pytest.mark.contract

SourceFactory = Callable[[Callable[..., str]], ObservationSource]

SOURCE_FACTORIES: dict[str, SourceFactory] = {
    "synthetic": lambda _: SyntheticSource(num_frames=9, width=64, height=48, square=8),
    "video_file": lambda make_video: VideoFileSource(make_video("contract.avi", num_frames=9)),
}


@pytest.fixture(params=sorted(SOURCE_FACTORIES))
def source(request: pytest.FixtureRequest, make_video: Callable[..., str]) -> ObservationSource:
    return SOURCE_FACTORIES[request.param](make_video)


def _drain(source: ObservationSource) -> list[Observation]:
    source.open()
    try:
        items: list[Observation] = []
        while (obs := source.read()) is not None:
            items.append(obs)
        assert source.read() is None, "a finished source must keep returning None"
        return items
    finally:
        source.close()


def test_read_before_open_fails(source: ObservationSource) -> None:
    with pytest.raises(SourceError):
        source.read()


def test_observations_match_info(source: ObservationSource) -> None:
    observations = _drain(source)
    assert observations
    if source.info.length is not None:
        assert len(observations) == source.info.length
    ids = [o.obs_id for o in observations]
    assert ids == sorted(set(ids)), "obs_id must strictly increase"
    times = [o.t for o in observations]
    assert all(t.clock == times[0].clock for t in times)
    assert all(b.t_ns >= a.t_ns for a, b in itertools.pairwise(times))
    for obs in observations:
        assert obs.provided() == dict(source.info.streams)
        assert obs.source_id == source.info.source_id


def test_reopen_restarts(source: ObservationSource) -> None:
    first = [o.obs_id for o in _drain(source)]
    second = [o.obs_id for o in _drain(source)]
    assert first == second


SinkFactory = Callable[[Path], ResultSink]
SINK_FACTORIES: dict[str, SinkFactory] = {
    "jsonl": lambda tmp: JsonLinesSink(str(tmp / "out" / "records.jsonl")),
    "memory": lambda tmp: MemorySink(),
}


def _record(obs_id: int) -> ResultRecord:
    return ResultRecord(
        obs_id=obs_id,
        source_id="s",
        t=Timestamp(obs_id, "s"),
        model_id="m",
        predictions={"det": DetectionsResult.empty("cam0")},
        verdicts=(Verdict(level=VerdictLevel.FLAGGED, rule_id="r", output="det", reasons=("x",)),),
        timings_s={"predict": 0.001},
    )


@pytest.mark.parametrize("name", sorted(SINK_FACTORIES))
def test_sink_accepts_records_and_closes_idempotently(name: str, tmp_path: Path) -> None:
    sink = SINK_FACTORIES[name](tmp_path)
    for i in range(3):
        sink.write(_record(i))
    sink.flush()
    sink.close()
    sink.close()


def test_jsonl_round_trip(tmp_path: Path) -> None:
    sink = JsonLinesSink(str(tmp_path / "r.jsonl"))
    for i in range(3):
        sink.write(_record(i))
    sink.close()
    lines = (tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["obs_id"] for line in lines] == [0, 1, 2]
    restored = result_from_dict(json.loads(lines[0])["predictions"]["det"])
    assert isinstance(restored, DetectionsResult)
    assert sink.written == 3

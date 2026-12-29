"""Real-time playback of video files, driven by a fake clock (no sleeping in tests)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from visionarch.adapters.io.sources import video_file
from visionarch.adapters.io.sources.video_file import VideoFileSource
from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.shared.core import SourceError

pytestmark = pytest.mark.unit

FPS = 25.0
FRAME = 1 / FPS


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(video_file, "time", fake)
    return fake


def _read_all(source: VideoFileSource, clock: FakeClock, work_s: float) -> list[int]:
    ids = []
    source.open()
    while (obs := source.read()) is not None:
        ids.append(obs.obs_id)
        clock.now += work_s  # the pipeline's time per frame
    source.close()
    return ids


def test_keeps_pace_when_the_pipeline_is_fast(
    clock: FakeClock, make_video: Callable[..., str]
) -> None:
    source = VideoFileSource(make_video(num_frames=10, fps=FPS), realtime=True)
    assert _read_all(source, clock, work_s=FRAME / 4) == list(range(10))
    assert clock.slept and all(s == pytest.approx(FRAME * 3 / 4) for s in clock.slept)


def test_skips_frames_a_camera_would_have_overwritten(
    clock: FakeClock, make_video: Callable[..., str]
) -> None:
    metrics = InMemoryMetrics()
    source = VideoFileSource(make_video(num_frames=12, fps=FPS), realtime=True, metrics=metrics)
    ids = _read_all(source, clock, work_s=FRAME * 2.3)
    # a frame is skipped when its successor is already due: the newest due frame is delivered
    assert ids == [0, 2, 4, 6, 9, 11]
    assert sum(metrics.values("source.skipped")) == 12 - len(ids)
    assert clock.slept == []  # always behind: never waits


def test_stride_and_realtime(clock: FakeClock, make_video: Callable[..., str]) -> None:
    source = VideoFileSource(make_video(num_frames=12, fps=FPS), realtime=True, stride=3)
    assert _read_all(source, clock, work_s=FRAME) == [0, 3, 6, 9]


def test_offline_mode_never_waits(clock: FakeClock, make_video: Callable[..., str]) -> None:
    source = VideoFileSource(make_video(num_frames=5, fps=FPS))
    assert _read_all(source, clock, work_s=1.0) == list(range(5))
    assert clock.slept == []


def test_decode_failure_after_grab(make_video: Callable[..., str]) -> None:
    source = VideoFileSource(make_video(num_frames=3))
    source.open()

    class Broken:
        def grab(self) -> bool:
            return True

        def retrieve(self) -> tuple[bool, Any]:
            return False, None

        def release(self) -> None: ...

    source._capture.release()
    source._capture = Broken()
    with pytest.raises(SourceError, match="cannot decode frame 0"):
        source.read()
    source.close()

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from visionarch.adapters.io.sinks.jsonl import JsonLinesSink
from visionarch.adapters.io.sources.synthetic import SyntheticSource
from visionarch.adapters.io.sources.video_file import VideoFileSource
from visionarch.shared.core import (
    SINKS,
    SOURCES,
    ConfigError,
    DetectionsResult,
    ResultRecord,
    SourceError,
    Timestamp,
)

pytestmark = pytest.mark.unit


def test_registered_names() -> None:
    assert SOURCES.get("synthetic") is SyntheticSource
    assert SOURCES.get("video_file") is VideoFileSource
    assert SINKS.get("jsonl") is JsonLinesSink


class TestVideoFileSource:
    def test_probe_and_decode(self, video_path: str) -> None:
        source = VideoFileSource(video_path, source_id="clip")
        assert source.info.nominal_rate_hz == pytest.approx(25.0)
        assert source.info.length == 12
        source.open()
        first = source.read()
        assert first is not None
        image = first.image("cam0")
        assert (image.height, image.width) == (48, 64)
        assert image.color == "bgr"
        second = source.read()
        assert second is not None
        assert second.t.seconds_since(first.t) == pytest.approx(1 / 25)
        source.close()
        source.close()  # idempotent

    def test_stride_keeps_original_indices(self, video_path: str) -> None:
        source = VideoFileSource(video_path, stride=5)
        assert source.info.length == 3
        source.open()
        ids = []
        while (obs := source.read()) is not None:
            ids.append(obs.obs_id)
        source.close()
        assert ids == [0, 5, 10]

    def test_default_source_id_is_the_file_stem(self, video_path: str) -> None:
        assert VideoFileSource(video_path).info.source_id == "clip"

    def test_fails_at_assembly(self, tmp_path: Path, video_path: str) -> None:
        with pytest.raises(ConfigError, match="not found"):
            VideoFileSource(str(tmp_path / "missing.avi"))
        broken = tmp_path / "broken.avi"
        broken.write_bytes(b"not a video")
        with pytest.raises(ConfigError, match="cannot decode"):
            VideoFileSource(str(broken))
        with pytest.raises(ConfigError):
            VideoFileSource(video_path, stride=0)

    def test_open_fails_if_file_disappears(self, make_video: Callable[..., str]) -> None:
        path = make_video("gone.avi", num_frames=2)
        source = VideoFileSource(path)
        Path(path).unlink()
        with pytest.raises(SourceError):
            source.open()


class TestSyntheticSource:
    def test_frames_move_and_end(self) -> None:
        source = SyntheticSource(num_frames=3, width=64, height=48, square=8)
        source.open()
        frames = [source.read() for _ in range(3)]
        assert source.read() is None
        pixels = [f.image("cam0").pixels for f in frames if f is not None]
        assert not np.array_equal(pixels[0], pixels[1])
        source.close()

    @pytest.mark.parametrize(
        "kwargs", [{"num_frames": -1}, {"fps": 0}, {"square": 0}, {"square": 500}]
    )
    def test_invalid(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ConfigError):
            SyntheticSource(**kwargs)  # type: ignore[arg-type]


class TestJsonLinesSink:
    def test_append_mode_and_unwritable_path(self, tmp_path: Path) -> None:
        path = tmp_path / "r.jsonl"
        record = ResultRecord(
            obs_id=0,
            source_id="s",
            t=Timestamp(0, "s"),
            model_id="m",
            predictions={"det": DetectionsResult.empty("cam0")},
        )
        for _ in range(2):
            sink = JsonLinesSink(str(path), append=True)
            sink.write(record)
            sink.close()
        assert len(path.read_text(encoding="utf-8").splitlines()) == 2
        with pytest.raises(ConfigError, match="closed"):
            sink.write(record)
        blocker = tmp_path / "file"
        blocker.write_text("x")
        with pytest.raises(ConfigError, match="cannot write"):
            JsonLinesSink(str(blocker / "nested" / "r.jsonl"))

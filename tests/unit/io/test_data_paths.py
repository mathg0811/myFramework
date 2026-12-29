from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from visionarch.adapters.io.data_paths import resolve_data_path
from visionarch.adapters.io.sources.video_file import VideoFileSource
from visionarch.shared.core import ConfigError

pytestmark = pytest.mark.unit


def test_plain_paths_are_unchanged() -> None:
    assert resolve_data_path("clips/a.mp4", {}) == Path("clips/a.mp4")


def test_data_paths_resolve_under_the_root(tmp_path: Path) -> None:
    env = {"VISIONARCH_DATA": str(tmp_path)}
    assert resolve_data_path("data://volleyball_pose/A/x.mp4", env) == (
        tmp_path / "volleyball_pose" / "A" / "x.mp4"
    )


@pytest.mark.parametrize(
    ("path", "env", "message"),
    [
        ("data://p/x.mp4", {}, "set VISIONARCH_DATA"),
        ("data://../secret", {"VISIONARCH_DATA": "/d"}, "stay inside"),
        ("data:///etc/passwd", {"VISIONARCH_DATA": "/d"}, "stay inside"),
        ("data://", {"VISIONARCH_DATA": "/d"}, "stay inside"),
    ],
)
def test_invalid_data_paths(path: str, env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        resolve_data_path(path, env)


def test_video_source_reads_data_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_video: Any
) -> None:
    video = Path(make_video("clip.avi", num_frames=3))
    monkeypatch.setenv("VISIONARCH_DATA", str(video.parent))
    source = VideoFileSource("data://clip.avi")
    assert source.info.source_id == "clip"

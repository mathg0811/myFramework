from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch_data.contracts.events import CourtPoint, EventLabels, EventMark
from visionarch_data.labeller import LabelSession, serve
from visionarch_data.manifest_io import load_venue_point_names

REPO = Path(__file__).resolve().parents[3]


def _labels(**overrides: Any) -> EventLabels:
    fields: dict[str, Any] = {
        "clip": "volleyball_pose/A/clip.mp4",
        "fps": 60.0,
        "frames": 100,
        "width": 1920,
        "height": 1080,
        "venue": "indoor-men",
        "events": (
            EventMark(event_type="contact", frame=40, player="p1", attack=0, point=(900, 200)),
            EventMark(event_type="takeoff", frame=20, player="p1", attack=0),
        ),
        "court_points": (CourtPoint(name="net_top_left", frame=0, point=(100.5, 300)),),
    }
    fields.update(overrides)
    return EventLabels(**fields)


def test_labels_round_trip_and_sort_by_frame() -> None:
    labels = _labels()
    assert [e.frame for e in labels.events] == [20, 40]
    data = json.loads(json.dumps(labels.to_dict()))
    assert EventLabels.from_dict(data).to_dict() == data


@pytest.mark.parametrize(
    "make",
    [
        lambda: EventMark(event_type="spike", frame=0, player="p1", attack=0),
        lambda: EventMark(event_type="contact", frame=-1, player="p1", attack=0),
        lambda: EventMark(event_type="contact", frame=0, player="", attack=0),
        lambda: EventMark(event_type="contact", frame=0, player="p", attack=0, point=(1, "x")),  # type: ignore[arg-type]
        lambda: EventMark(
            event_type="contact", frame=0, player="p", attack=0, point=(1, float("nan"))
        ),
        lambda: CourtPoint(name="", frame=0, point=(0, 0)),
        lambda: _labels(fps=0.0),
        lambda: _labels(events=(EventMark(event_type="landing", frame=100, player="p", attack=0),)),
        lambda: _labels(
            events=(
                EventMark(event_type="landing", frame=1, player="p", attack=0, point=(2000, 1)),
            )
        ),
        lambda: _labels(
            events=(
                EventMark(event_type="landing", frame=1, player="p", attack=0),
                EventMark(event_type="landing", frame=5, player="p", attack=0),
            )
        ),
        lambda: _labels(
            court_points=(
                CourtPoint(name="a", frame=0, point=(1, 1)),
                CourtPoint(name="a", frame=1, point=(2, 2)),
            )
        ),
        lambda: _labels(court_points=(CourtPoint(name="a", frame=100, point=(1, 1)),)),
        lambda: EventLabels.from_dict({**_labels().to_dict(), "schema_version": 9}),
    ],
)
def test_invalid_labels_are_rejected(make: Any) -> None:
    with pytest.raises(ContractViolation):
        make()


def test_venue_profile_of_the_project() -> None:
    name, points = load_venue_point_names(REPO / "projects/volleyball_pose/venues/indoor_men.yaml")
    assert name == "indoor-men"
    assert "antenna_top_left" in points and len(points) == len(set(points))


def test_venue_profile_errors(tmp_path: Path) -> None:
    bad = tmp_path / "v.yaml"
    bad.write_text("name: x\nreferences: [{name: a}, {name: a}]\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_venue_point_names(bad)
    bad.write_text("name: x\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_venue_point_names(bad)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[str, LabelSession]]:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(bytes(range(256)) * 10)
    session = LabelSession(
        clip_path=clip,
        clip_name="volleyball_pose/A/clip.mp4",
        labels_path=tmp_path / "out" / "clip.labels.json",
        fps=60.0,
        frames=100,
        width=1920,
        height=1080,
        venue="indoor-men",
        court_points=("net_top_left", "net_top_right"),
    )
    httpd = serve(session, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", session
    httpd.shutdown()
    httpd.server_close()


def _get(url: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def _post(url: str, data: Any) -> tuple[int, dict[str, Any]]:
    body = json.dumps(data).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_page_info_and_empty_labels(server: tuple[str, LabelSession]) -> None:
    base, _ = server
    status, _, page = _get(base + "/")
    assert status == 200 and b"event labelling" in page
    info = json.loads(_get(base + "/api/info")[2])
    assert info["event_types"] == ["takeoff", "contact", "landing"]
    assert info["court_point_names"] == ["net_top_left", "net_top_right"]
    labels = json.loads(_get(base + "/api/labels")[2])
    assert labels["events"] == [] and labels["clip"] == "volleyball_pose/A/clip.mp4"
    assert _get(base + "/nothing")[0] == 404


def test_video_supports_byte_ranges(server: tuple[str, LabelSession]) -> None:
    base, _ = server
    status, headers, body = _get(base + "/video")
    assert status == 200 and len(body) == 2560 and headers["Accept-Ranges"] == "bytes"
    status, headers, body = _get(base + "/video", {"Range": "bytes=10-19"})
    assert status == 206 and body == bytes(range(10, 20))
    assert headers["Content-Range"] == "bytes 10-19/2560"
    status, _, body = _get(base + "/video", {"Range": "bytes=-5"})
    assert status == 206 and body == bytes(range(251, 256))
    status, _, body = _get(base + "/video", {"Range": "bytes=2550-"})
    assert status == 206 and len(body) == 10
    assert _get(base + "/video", {"Range": "bytes=9999-"})[0] == 416


def test_save_validates_and_writes(server: tuple[str, LabelSession]) -> None:
    base, session = server
    labels = _labels().to_dict()
    status, body = _post(base + "/api/labels", labels)
    assert status == 200 and body["events"] == 2
    assert (
        EventLabels.from_dict(json.loads(session.labels_path.read_text("utf-8"))).to_dict()
        == labels
    )
    assert json.loads(_get(base + "/api/labels")[2]) == labels
    broken = {**labels, "events": [{"event_type": "spike", "frame": 1, "player": "p", "attack": 0}]}
    status, body = _post(base + "/api/labels", broken)
    assert status == 400 and "spike" in body["error"]
    status, body = _post(base + "/api/labels", {**labels, "clip": "other.mp4"})
    assert status == 400
    assert _post(base + "/nothing", {})[0] == 404


def test_existing_labels_of_another_clip_are_refused(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    path = tmp_path / "clip.labels.json"
    path.write_text(json.dumps(_labels(clip="other.mp4").to_dict()), encoding="utf-8")
    session = LabelSession(
        clip_path=clip,
        clip_name="volleyball_pose/A/clip.mp4",
        labels_path=path,
        fps=60.0,
        frames=100,
        width=1920,
        height=1080,
    )
    with pytest.raises(ConfigError, match="labels"):
        session.load()
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        session.load()
    with pytest.raises(ConfigError):
        LabelSession(
            clip_path=tmp_path / "missing.mp4",
            clip_name="x",
            labels_path=path,
            fps=1.0,
            frames=1,
            width=1,
            height=1,
        )

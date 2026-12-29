"""Court calibration from labelled points (#91): synthetic clicks with an exact camera."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from visionarch.modules.analysis.flight import FlightPhases
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.ops.geometry import Camera
from visionarch_data.calibrate import calibrate_from_labels
from visionarch_data.cli import main
from visionarch_data.contracts.events import CourtPoint, EventLabels
from visionarch_data.manifest_io import load_venue

REPO = Path(__file__).resolve().parents[3]
VENUE = REPO / "projects/volleyball_pose/venues/indoor_men.yaml"
SIZE = (1920, 1080)


def _camera() -> Camera:
    """Behind side A's end line at chest height, looking along the court (like the rally)."""
    position, target = np.array([-9.0, 2.0, 1.4]), np.array([9.0, 4.5, 1.2])
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    return Camera(
        focal_px=1500.0,
        center=(960.0, 540.0),
        k1=-0.05,
        rotation=rotation,
        translation=-rotation @ position,
        size=SIZE,
    )


def _labels(names: list[str] | None = None, net_z: float = 2.43) -> EventLabels:
    _, references = load_venue(VENUE)
    camera = _camera()
    points = []
    for ref in references:
        if names is not None and ref.name not in names:
            continue
        world = np.array(ref.world)
        if ref.name.startswith("net_top"):
            world[2] = net_z
        u, v = camera.project(world[None])[0]
        points.append(CourtPoint(name=ref.name, frame=0, point=(float(u), float(v))))
    return EventLabels(
        clip="volleyball_pose/A/clip.mp4",
        fps=60.0,
        frames=10,
        width=SIZE[0],
        height=SIZE[1],
        venue="indoor-men",
        court_points=tuple(points),
    )


def test_the_camera_is_recovered_from_exact_clicks() -> None:
    _, references = load_venue(VENUE)
    result = calibrate_from_labels(_labels(), references)
    camera = result.calibration.camera
    assert np.linalg.norm(camera.position - _camera().position) < 0.01
    report = result.to_dict(clip="c", venue="indoor-men")
    assert report["rms_px"] < 0.05
    assert not any(r["outlier"] for r in report["references"])


def test_a_net_at_the_wrong_height_is_named() -> None:
    _, references = load_venue(VENUE)
    report = calibrate_from_labels(_labels(net_z=2.24), references).to_dict()
    flagged = {r["name"] for r in report["references"] if r["outlier"]}
    assert flagged & {"net_top_left", "net_top_right"}


def test_too_few_or_unknown_points_are_config_errors() -> None:
    _, references = load_venue(VENUE)
    few = _labels(["corner_a_left", "corner_a_right", "net_top_left"])
    with pytest.raises(ConfigError):
        calibrate_from_labels(few, references)
    with pytest.raises(ConfigError):
        calibrate_from_labels(_labels(), references[:-2])


def test_the_cli_writes_the_file_flight_phases_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VISIONARCH_DATA", str(tmp_path))
    labels = tmp_path / "clip.mp4.labels.json"
    labels.write_text(json.dumps(_labels().to_dict()), encoding="utf-8")
    out = io.StringIO()
    code = main(["calibrate", "--labels", str(labels), "--venue", str(VENUE)], out=out)
    assert code == 0, out.getvalue()
    camera_file = tmp_path / "clip.mp4.camera.json"
    assert "rms" in out.getvalue() and camera_file.is_file()
    analyzer = FlightPhases(camera_file=str(camera_file))
    assert analyzer._camera is not None
    assert np.linalg.norm(analyzer._camera.position - _camera().position) < 0.01

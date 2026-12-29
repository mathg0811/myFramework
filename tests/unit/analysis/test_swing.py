"""Arm swings on synthetic calibrated scenes with exact answers (#104)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from visionarch.apps.testing import STANDING_COCO17, image_observation
from visionarch.modules.analysis.swing import ArmSwing
from visionarch.shared.core import (
    AnalysisInput,
    ConfigError,
    ContractViolation,
    Event,
    EventsResult,
    KeypointsResult,
    TracksResult,
)
from visionarch.shared.ops.geometry import Camera

pytestmark = pytest.mark.unit

FPS = 100.0
SHOULDER, ELBOW, WRIST = 6, 8, 10  # right arm
UPPER, LOWER = 0.3, 0.25  # arm segment lengths, metres


def _camera() -> Camera:
    """6 m in front of the player (along +y), 2 m up, looking slightly down."""
    tilt = math.radians(5.0)
    forward = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
    down = np.array([0.0, -math.sin(tilt), -math.cos(tilt)])
    rotation = np.stack([np.cross(down, forward), down, forward])
    position = np.array([0.0, -6.0, 2.0])
    return Camera(
        focal_px=1400.0,
        center=(960.0, 540.0),
        k1=0.0,
        rotation=rotation,
        translation=-rotation @ position,
        size=(1920, 1080),
    )


def _body() -> np.ndarray:
    """(17, 3) standing joints facing the camera, ankles 0.1 m above the floor at the origin."""
    x = (STANDING_COCO17[:, 0] - 0.5) * 1.8
    z = (0.98 - STANDING_COCO17[:, 1]) * 1.8 + 0.1
    return np.stack([x, np.zeros(17), z], axis=-1)


def _run(swing_plane: str, overhead: bool = True) -> tuple[list[Event], float, float]:
    """A straight right arm turning once around the shoulder in 0.5 s; (events, speed, reach)."""
    camera = _camera()
    analyzer = ArmSwing(camera=camera, ankle_height_m=0.1, speed_span_s=0.02)
    body = _body()
    shoulder = body[SHOULDER]
    omega = 2 * math.pi / 0.5
    events: list[Event] = []
    for i in range(round(1.5 * FPS)):
        t = i / FPS
        theta = omega * min(max(t - 0.3, 0.0), 0.5)  # 0 = hanging down
        if not overhead:
            theta = min(theta, math.radians(60))
        sin, cos = math.sin(theta), math.cos(theta)
        u = np.array([sin, 0.0, -cos]) if swing_plane == "across" else np.array([0.0, -sin, -cos])
        points = body.copy()
        points[ELBOW] = shoulder + UPPER * u
        points[WRIST] = shoulder + (UPPER + LOWER) * u
        image = camera.project(points)
        lo, hi = image.min(axis=0), image.max(axis=0)
        pose = KeypointsResult(
            stream="cam0",
            skeleton="coco17",
            boxes=np.asarray([[*lo, *hi]], np.float32),
            box_scores=np.ones(1, np.float32),
            points=image[None].astype(np.float32),
            point_scores=np.ones((1, 17), np.float32),
            valid=np.ones((1, 17), bool),
        )
        tracks = TracksResult(
            source_output="pose",
            track_ids=np.asarray([0]),
            hits=np.asarray([10]),
            confirmed=np.asarray([True]),
        )
        item = AnalysisInput(
            observation=image_observation(i, fps=FPS, height=2, width=2),
            predictions={"pose": pose, "tracks": tracks},
            final=i == round(1.5 * FPS) - 1,
        )
        out = analyzer.update(item)["swings"]
        assert isinstance(out, EventsResult)
        events += out.events
    speed = (UPPER + LOWER) * omega
    reach = shoulder[2] + UPPER + LOWER + 0.37 * LOWER
    return [e for e in events if e.values["right_arm"] == 1.0], speed, reach


def test_a_swing_across_the_view_is_measured_in_metres() -> None:
    (event,), speed, reach = _run("across")
    v = event.values
    # Speed over >= 2 frames is a chord over an arc: within 1 % of the instantaneous speed.
    assert v["peak_wrist_speed_mps"] == pytest.approx(speed, rel=0.01)
    assert v["hand_reach_height_m"] == pytest.approx(reach, abs=0.01)
    assert v["wrist_reach_height_m"] == pytest.approx(reach - 0.37 * LOWER, abs=0.01)
    assert event.units["peak_wrist_speed_mps"] == "m/s"


def test_a_swing_toward_the_camera_is_only_approximate() -> None:
    # One view (ADR-0002 S2): the motion along the line of sight is lost, and an arm reaching
    # toward the camera sits in front of the body plane it is placed on, which scales the rest.
    # Documented, not hidden: here the peak is off by up to a fifth, and the swing may split
    # where the wrist moves along the line of sight.
    events, speed, reach = _run("toward")
    assert events
    peak = max(e.values["peak_wrist_speed_mps"] for e in events)
    assert peak == pytest.approx(speed, rel=0.2)
    assert peak != pytest.approx(speed, rel=0.02)
    # At the top the wrist moves along the line of sight: too slow to count, so the reach of the
    # fast part ends a few centimetres below the top.
    assert max(e.values["hand_reach_height_m"] for e in events) == pytest.approx(reach, abs=0.06)


def test_a_swing_below_the_shoulder_is_not_an_overhand_hit() -> None:
    events, _, _ = _run("across", overhead=False)
    assert events == []


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"min_speed_mps": 0.0}, {"min_samples": 0}, {"hand_extension": -1.0}],
)
def test_invalid_settings_are_config_errors(kwargs: dict[str, float]) -> None:
    camera = None if not kwargs else _camera()
    with pytest.raises(ConfigError):
        ArmSwing(camera=camera, **kwargs)  # type: ignore[arg-type]


def test_wrong_inputs_are_contract_violations() -> None:
    analyzer = ArmSwing(camera=_camera())
    pose = KeypointsResult(
        stream="cam0",
        skeleton="coco17",
        boxes=np.zeros((1, 4), np.float32),
        box_scores=np.ones(1, np.float32),
        points=np.zeros((1, 17, 2), np.float32),
        point_scores=np.ones((1, 17), np.float32),
        valid=np.ones((1, 17), bool),
    )
    tracks = TracksResult(
        source_output="other",
        track_ids=np.asarray([0]),
        hits=np.asarray([1]),
        confirmed=np.asarray([True]),
    )
    item = AnalysisInput(
        observation=image_observation(0, fps=FPS, height=2, width=2),
        predictions={"pose": pose, "tracks": tracks},
    )
    with pytest.raises(ContractViolation):
        analyzer.update(item)

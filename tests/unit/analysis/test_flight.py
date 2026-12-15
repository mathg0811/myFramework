from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from visionarch.analysis.flight import FlightPhases
from visionarch.core import (
    AnalysisInput,
    ConfigError,
    ContractViolation,
    Event,
    EventsResult,
    KeypointsResult,
    TracksResult,
)
from visionarch.ops.geometry import G
from visionarch.ops.kinematics import centre_of_mass
from visionarch.telemetry.memory import InMemoryMetrics
from visionarch.testing import STANDING_COCO17, image_observation

FPS = 60.0
PPM = 100.0  # pixels per metre at the person's depth
STATURE_PX = 180.0  # a 1.8 m person
GROUND_Y = 900.0


def standing(height_px: float, x: float, foot_y: float) -> np.ndarray:
    """(17, 2) COCO17 keypoints of a person standing with the ankles at ``(x, foot_y)``."""
    return STANDING_COCO17 * height_px + (x - 0.5 * height_px, foot_y - 0.98 * height_px)


def _frame(
    obs_id: int,
    rise_px: float,
    *,
    track_id: int = 0,
    confirmed: bool = True,
    com_shift_px: float | None = None,
    ankles_visible: bool = True,
) -> AnalysisInput:
    """One person, lifted rigidly by ``rise_px``; ``com_shift_px`` moves all but the ankles."""
    points = standing(STATURE_PX, x=500.0, foot_y=GROUND_Y - rise_px)
    if com_shift_px is not None:
        points[:15, 1] = standing(STATURE_PX, x=500.0, foot_y=GROUND_Y - com_shift_px)[:15, 1]
    top = GROUND_Y - rise_px - 0.98 * STATURE_PX
    valid = np.ones((1, 17), bool)
    valid[0, 15:] = ankles_visible
    pose = KeypointsResult(
        stream="cam0",
        skeleton="coco17",
        boxes=np.asarray([[410.0, top, 590.0, top + STATURE_PX]], np.float32),
        box_scores=np.ones(1, np.float32),
        points=points[None].astype(np.float32),
        point_scores=np.ones((1, 17), np.float32),
        valid=valid,
    )
    tracks = TracksResult(
        source_output="pose",
        track_ids=np.asarray([track_id]),
        hits=np.asarray([10]),
        confirmed=np.asarray([confirmed]),
    )
    return AnalysisInput(
        observation=image_observation(obs_id, fps=FPS, height=2, width=2),
        predictions={"pose": pose, "tracks": tracks},
    )


def ballistic(height_m: float, takeoff_s: float) -> Callable[[float], float]:
    """Foot rise in pixels of a jump of ``height_m`` leaving the ground at ``takeoff_s``."""
    v0 = math.sqrt(2 * G * height_m)
    flight = 2 * v0 / G

    def rise(t: float) -> float:
        s = t - takeoff_s
        return PPM * (v0 * s - G * s * s / 2) if 0 <= s <= flight else 0.0

    return rise


def _run(
    analyzer: FlightPhases, rise: Callable[[float], float], seconds: float = 2.0
) -> list[Event]:
    events: list[Event] = []
    for i in range(round(seconds * FPS)):
        out = analyzer.update(_frame(i, rise(i / FPS)))["flights"]
        assert isinstance(out, EventsResult)
        events.extend(out.events)
    return events


def test_a_ballistic_jump_is_measured_from_gravity_and_time() -> None:
    height = 0.5
    takeoff = 0.5 + 0.5 / FPS  # between frames: the crossings are interpolated
    analyzer = FlightPhases(stature_m=1.8)
    (event,) = _run(analyzer, ballistic(height, takeoff))
    # Take-off and landing are both timed where the foot crosses the contact level (2 % of the
    # box) above the ground: the measured flight is the part of the parabola above that level.
    contact_m = 0.02 * STATURE_PX / PPM
    expected_t = 2 * math.sqrt(2 * (height - contact_m) / G)
    above_contact = expected_t
    v = event.values
    assert event.event_type == "flight" and event.track_id == 0
    assert v["flight_time_s"] == pytest.approx(expected_t, abs=2e-3)
    assert event.duration_s == pytest.approx(v["flight_time_s"], abs=1e-6)
    assert v["height_flight_time_m"] == pytest.approx(G * v["flight_time_s"] ** 2 / 8)
    assert v["gravity_px_per_m"] == pytest.approx(PPM, rel=1e-6)
    assert v["com_rise_gravity_m"] == pytest.approx(height - contact_m, abs=2e-3)
    assert v["foot_rise_gravity_m"] == pytest.approx(height, abs=2e-3)
    assert v["apex_after_takeoff_s"] == pytest.approx(above_contact / 2, abs=2e-3)
    assert v["scale_gravity_over_stature"] == pytest.approx(1.0, rel=1e-3)
    assert v["fit_residual_px"] < 1e-3
    assert event.units["gravity_px_per_m"] == "px/m"
    assert event.uncertainty["flight_time_s"] == pytest.approx(1 / FPS)
    assert event.t_start.clock == "cam0"


def _standing_rows() -> tuple[float, float, float]:
    """Rows above the ground of the standing CoM, the higher wrist, and its hand (pixels)."""
    points = standing(STATURE_PX, x=500.0, foot_y=GROUND_Y)
    com, _ = centre_of_mass(points[None], np.ones((1, 17), bool))
    side = 9 + int(np.argmin(points[9:11, 1]))
    wrist, elbow = points[side, 1], points[side - 2, 1]
    hand = wrist + 0.37 * (wrist - elbow)
    return GROUND_Y - float(com[0, 1]), GROUND_Y - float(wrist), GROUND_Y - float(hand)


@pytest.mark.parametrize("contact_rise", [0.02, 0.04])
def test_the_jump_height_is_the_com_apex_above_the_floor(contact_rise: float) -> None:
    # D-054: the apex of the fitted CoM curve above the floor, independent of when the take-off
    # and landing are detected (a higher contact level detects them later and earlier).
    height, ankle = 0.5, 0.1
    com_px, wrist_px, hand_px = _standing_rows()
    analyzer = FlightPhases(contact_rise=contact_rise, ankle_height_m=ankle)
    (event,) = _run(analyzer, ballistic(height, 0.5 + 0.3 / FPS))
    v = event.values
    assert v["com_apex_height_m"] == pytest.approx(com_px / PPM + height + ankle, abs=2e-3)
    assert v["com_apex_above_ground_px"] == pytest.approx(com_px + height * PPM, abs=0.2)
    assert v["apex_t_s"] == pytest.approx(0.5 + 0.3 / FPS + math.sqrt(2 * height / G), abs=2e-3)
    # Sampled at frames, not at the apex: within the rise of one frame around the apex.
    assert v["wrist_peak_height_m"] == pytest.approx(wrist_px / PPM + height + ankle, abs=3e-3)
    assert v["hand_peak_height_m"] == pytest.approx(hand_px / PPM + height + ankle, abs=3e-3)
    assert event.units["com_apex_height_m"] == "m"
    # The rise from the detected take-off still depends on the contact level (auxiliary).
    contact_m = contact_rise * STATURE_PX / PPM
    assert v["com_rise_gravity_m"] == pytest.approx(height - contact_m, abs=2e-3)


@pytest.mark.parametrize("drift_px", [-25.0, 25.0])
def test_landing_at_another_depth_is_found_from_the_stopping_foot(drift_px: float) -> None:
    # Jumping toward (+) or away from (-) the camera: the landing row differs from the take-off
    # row by 25 px (14 % of the box). A fixed contact row would land early or never.
    height, takeoff = 0.5, 0.5
    flight = 2 * math.sqrt(2 * G * height) / G
    rise = ballistic(height, takeoff)

    def drifting(t: float) -> float:
        progress = min(max((t - takeoff) / flight, 0.0), 1.0)
        return rise(t) - drift_px * progress

    (event,) = _run(FlightPhases(), drifting)
    assert event.values["flight_time_s"] == pytest.approx(flight, abs=2.5 / FPS)


def test_keypoint_jitter_does_not_end_the_flight_early() -> None:
    # 1 % of the box of row jitter per frame, as a pose model shows: a one-frame speed would look
    # like a stopped foot long before the landing.
    height, takeoff = 0.5, 0.5
    contact_m = 0.02 * STATURE_PX / PPM
    expected = 2 * math.sqrt(2 * (height - contact_m) / G)
    rise = ballistic(height, takeoff)
    errors = []
    for seed in range(10):
        noise = np.random.default_rng(seed).normal(0.0, 0.01 * STATURE_PX, 200)

        def jittered(t: float, n: np.ndarray = noise) -> float:
            return rise(t) + float(n[round(t * FPS)])

        events = _run(FlightPhases(), jittered)
        errors += [e.values["flight_time_s"] - expected for e in events]
    assert len(errors) == 10
    assert abs(float(np.median(errors))) < 1.5 / FPS


def test_two_jumps_give_two_events() -> None:
    first, second = ballistic(0.4, 0.5), ballistic(0.6, 1.8)
    events = _run(FlightPhases(), lambda t: first(t) + second(t), seconds=3.2)
    assert [round(e.values["foot_rise_gravity_m"], 2) for e in events] == [0.4, 0.6]


def test_standing_and_jitter_give_no_flight() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, 120)
    assert _run(FlightPhases(), lambda t: float(noise[round(t * FPS)])) == []


def test_a_short_hop_is_rejected() -> None:
    metrics = InMemoryMetrics()
    analyzer = FlightPhases(metrics=metrics)
    assert _run(analyzer, ballistic(0.03, 0.5)) == []  # 0.16 s flight, rise below takeoff
    assert _run(FlightPhases(metrics=metrics, takeoff_rise=0.03), ballistic(0.06, 0.5)) == []
    assert metrics.values("analysis.flights.rejected")


def test_feet_rising_while_the_body_does_not_fly_is_rejected() -> None:
    # Feet tucked up while the rest of the body sinks and rises again (no free fall of the CoM).
    metrics = InMemoryMetrics()
    analyzer = FlightPhases(metrics=metrics)
    events: list[Event] = []
    for i in range(120):
        t = i / FPS
        s = (t - 0.5) / 0.5
        lifted = 0 <= s <= 1
        rise = 40.0 * math.sin(math.pi * s) if lifted else 0.0
        out = analyzer.update(_frame(i, rise, com_shift_px=-rise if lifted else 0.0))
        events.extend(out["flights"].events)  # type: ignore[attr-defined]
    assert events == []
    assert sum(metrics.values("analysis.flights.rejected")) == 1


def test_a_track_lost_in_flight_abandons_the_flight() -> None:
    analyzer = FlightPhases()
    rise = ballistic(0.5, 0.5)
    events = []
    for i in range(120):
        t = i / FPS
        if 0.7 < t < 0.9:  # the person is not visible
            continue
        events.extend(analyzer.update(_frame(i, rise(t)))["flights"].events)  # type: ignore[attr-defined]
    assert events == []


def test_hidden_ankles_inside_a_flight_abandon_it() -> None:
    analyzer = FlightPhases(max_gap_s=0.05)
    rise = ballistic(0.5, 0.5)
    events = []
    for i in range(120):
        t = i / FPS
        frame = _frame(i, rise(t), ankles_visible=not 0.7 < t < 0.8)
        events.extend(analyzer.update(frame)["flights"].events)  # type: ignore[attr-defined]
    assert events == []


def test_stream_end_drops_an_open_flight_and_unconfirmed_tracks_are_ignored() -> None:
    metrics = InMemoryMetrics()
    analyzer = FlightPhases(metrics=metrics)
    rise = ballistic(0.5, 0.5)
    for i in range(45):
        analyzer.update(_frame(i, rise(i / FPS)))
    last = _frame(45, rise(45 / FPS))
    final = AnalysisInput(observation=last.observation, predictions=last.predictions, final=True)
    assert analyzer.update(final)["flights"].events == ()  # type: ignore[attr-defined]
    assert metrics.values("analysis.flights.rejected") == [1]
    unconfirmed = FlightPhases()
    events = []
    for i in range(120):
        out = unconfirmed.update(_frame(i, rise(i / FPS), confirmed=False))
        events.extend(out["flights"].events)  # type: ignore[attr-defined]
    assert events == []


def test_tracks_of_another_output_are_a_contract_violation() -> None:
    frame = _frame(0, 0.0)
    tracks = TracksResult(
        source_output="det",
        track_ids=np.asarray([0]),
        hits=np.asarray([1]),
        confirmed=np.asarray([False]),
    )
    bad = AnalysisInput(
        observation=frame.observation, predictions={**frame.predictions, "tracks": tracks}
    )
    with pytest.raises(ContractViolation):
        FlightPhases().update(bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"contact_rise": 0.1, "takeoff_rise": 0.05},
        {"min_flight_s": 2.0},
        {"ground_window_s": 0.0},
        {"stature_m": 0.0},
        {"ankle_height_m": -0.1},
        {"hand_extension": -1.0},
    ],
)
def test_invalid_settings_are_config_errors(kwargs: dict[str, float]) -> None:
    with pytest.raises(ConfigError):
        FlightPhases(**kwargs)  # type: ignore[arg-type]


def test_declares_its_inputs_and_output() -> None:
    analyzer = FlightPhases(keypoints="p", tracks="t", output="jumps")
    assert dict(analyzer.inputs) == {"p": "keypoints", "t": "tracks"}
    assert dict(analyzer.outputs) == {"jumps": "events"}


def test_registered_and_chains_after_the_tracker() -> None:
    import visionarch.analysis.tracking  # noqa: F401  (registers iou_tracker)
    from visionarch.core import ANALYZERS, check_analyzer_chain

    chain = [ANALYZERS.get("iou_tracker")(), ANALYZERS.get("flight_phases")()]
    available = check_analyzer_chain({"pose": "keypoints"}, chain)
    assert available["flights"] == "events"

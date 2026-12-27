"""Flight phases of tracked people: take-off, landing, and what gravity says (ADR-0002 S1).

A person is airborne while both ankles are above the ground. The ground is the image row of the
lower ankle over the recent grounded past of the same track (a median, so a single bad frame does
not move it). Two thresholds, as fractions of the person's box height, give hysteresis:
``takeoff_rise`` confirms a flight, and the crossing of the lower ``contact_rise`` timestamps the
take-off, interpolated between frames.

Landing is found from motion, not from the take-off row: a player who jumps toward or away from
the camera lands on another image row (perspective), so the foot either passes the take-off row
early or never reaches it. Instead, once the foot has come down at least half of its rise, the
landing is *detected* when its downward speed (measured over at least ``speed_span_s``, against
keypoint jitter) stays below ``landing_stop_ratio`` of the fastest descent for
``landing_confirm`` frames — the impact stops the foot. The landing row is the median foot row of
those frames, and the landing is *timed* like the take-off: where the descending foot crosses
``contact_rise`` above that row.

Each completed flight becomes one ``flight`` event with measurements that rest on gravity and time,
the only exact references in monocular video (ADR-0002 §2.4):

- a ballistic fit of the centre of mass gives the image scale at the person's depth
  (``gravity_px_per_m``) and the apex of the CoM curve between frames;
- **the jump height (F1) is the height of that apex above the floor, in world coordinates**
  (``com_apex_height_m``, D-054), when the camera is calibrated (``camera``): the ankles' midpoint
  while planted before take-off and after landing is back-projected onto the floor (at
  ``ankle_height_m``), the floor position at the
  apex time is interpolated between them (constant horizontal velocity in flight), and the apex
  ray is intersected with the vertical line there. Neither the exact take-off nor landing instant
  enters the height;
- the reach of the hitting hand (F3, approximate), the same way: the highest wrist, and the hand
  extrapolated along the forearm (``wrist_peak_height_m``, ``hand_peak_height_m``). A fast swing is
  blurred and sampled coarsely, and the hand is not above the feet, so this is approximate;
- without a camera, the same heights from the gravity scale alone (``*_gravity_m``): a 1.3 m
  lever on the scale error, so they are auxiliary (#99);
- auxiliary: ``flight_time_s``, ``height_flight_time_m = g T² / 8`` (no image scale at all) and
  the rise from the take-off (``com_rise_gravity_m``). They depend on the contact-level timing,
  which detects take-off late and landing early (#99).

The flight-time height and the gravity-scaled rise are independent estimates; their agreement is
the plausibility check.

Known limits, to be measured against labelled events (#78):

- ``contact_rise`` is crossed after the true take-off, and landing is resolved to a frame:
  ``flight_time_s`` carries about one frame of error per end, reflected in its uncertainty.
- People land with bent knees, so the flight is not symmetric and ``g T² / 8`` over-estimates
  the CoM rise (SportsPose 3D: +5 cm at the median, #95).
- Moving in depth before take-off moves the ground row (perspective); an approach run toward or
  away from the camera can look like a small rise. ``min_flight_s`` and the ballistic fit
  (downward acceleration of the CoM) reject most such cases.
- Needs the COCO17 skeleton (ankles and the CoM segment model).
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.analysis import ANALYZERS, AnalysisInput
from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.results import (
    Event,
    EventsResult,
    KeypointsResult,
    Result,
    TracksResult,
)
from visionarch.shared.core.skeletons import COCO17
from visionarch.shared.core.types import Timestamp
from visionarch.shared.ops.geometry import (
    F64,
    BallisticFit,
    Camera,
    G,
    fit_ballistic,
    flight_time_height,
)
from visionarch.shared.ops.kinematics import centre_of_mass

_ANKLES = [COCO17.keypoints.index("left_ankle"), COCO17.keypoints.index("right_ankle")]
_ELBOWS = [COCO17.keypoints.index("left_elbow"), COCO17.keypoints.index("right_elbow")]
_WRISTS = [COCO17.keypoints.index("left_wrist"), COCO17.keypoints.index("right_wrist")]


@dataclass(frozen=True, slots=True)
class _Sample:
    t: float  # seconds on the observation clock
    foot_y: float  # image row of the lower ankle (y grows downward)
    com_y: float
    box_h: float
    coverage: float
    wrist_y: float = float("nan")  # image row of the higher valid wrist
    hand_y: float = float("nan")  # that wrist extrapolated along its forearm
    foot_x: float = float("nan")  # image position of the ankles' midpoint
    foot_mid_y: float = float("nan")
    com_x: float = float("nan")
    wrist_x: float = float("nan")
    hand_x: float = float("nan")


@dataclass(slots=True)
class _Flight:
    takeoff_t: float
    com_takeoff_y: float
    ground: float
    box_h: float
    samples: list[_Sample]
    planted: tuple[float, float] = (float("nan"), float("nan"))  # ankles' midpoint before take-off
    apex_y: float = float("inf")
    peak_descent: float = 0.0  # fastest downward foot speed after the apex, px/s
    stopped: int = 0  # consecutive frames with the foot stopped


@dataclass(slots=True)
class _TrackState:
    grounded: deque[_Sample] = field(default_factory=deque)
    flight: _Flight | None = None
    last_t: float = 0.0


def load_camera(path: str) -> Camera:
    """Read a camera JSON file (``Camera.to_dict``)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return Camera.from_dict(data.get("camera", data))
    except (OSError, ValueError, ContractViolation) as error:
        raise ConfigError(f"flight_phases: cannot read camera_file {path!r}: {error}") from None


def _crossing(a: _Sample, b: _Sample, level: float) -> tuple[float, float]:
    """Time and CoM row where the foot row passes ``level`` between samples ``a`` and ``b``."""
    span = b.foot_y - a.foot_y
    w = 0.5 if span == 0 else float(np.clip((level - a.foot_y) / span, 0.0, 1.0))
    return a.t + w * (b.t - a.t), a.com_y + w * (b.com_y - a.com_y)


def _planted(samples: list[_Sample]) -> tuple[float, float]:
    """Median image position of the ankles' midpoint over samples with the feet on the floor."""
    return (
        float(np.median([s.foot_x for s in samples])),
        float(np.median([s.foot_mid_y for s in samples])),
    )


class FlightPhases:
    """Detects flights of tracked people and measures them (one ``events`` output).

    Args:
        keypoints: Named ``keypoints`` output (COCO17).
        tracks: Named ``tracks`` output whose ids refer to ``keypoints``.
        output: Name of the produced ``events`` output.
        event_type: Event type of a flight.
        ground_window_s: Grounded past from which the ground row is taken.
        takeoff_rise: Foot rise above the ground, as a fraction of the box height, that confirms
            a flight.
        contact_rise: Foot rise below which the person is on the ground; its crossing times the
            take-off. Must be below ``takeoff_rise``.
        landing_stop_ratio: The foot has stopped when its downward speed is below this fraction
            of the fastest descent so far.
        landing_confirm: Consecutive stopped frames that confirm a landing.
        speed_span_s: Shortest time over which the foot speed is measured.
        min_flight_s: Shorter flights are rejected (steps, jitter).
        max_flight_s: Longer "flights" are abandoned (no human jump lasts this long).
        max_gap_s: Longest stretch without usable ankles inside a flight before it is abandoned.
        min_coverage: Least visible mass fraction for a sample to be used.
        confirmed_only: Use only confirmed tracks.
        stature_m: Optional stature prior; adds the scale it implies (box height / stature) next
            to the gravity scale as a cross-check, never as a measurement.
        ankle_height_m: Height of the ankle keypoint above the floor (with shoes) when standing;
            turns heights above the ground row into heights above the floor.
        camera: Calibrated camera of the keypoints' image (world z up, metres); enables the
            world-coordinate heights. Without it only the gravity-scaled heights are reported.
        camera_file: The same camera as a JSON file (``Camera.to_dict``, as written by
            ``visionarch-data calibrate``); for configs. Not together with ``camera``.
        hand_extension: Wrist-to-hand-contact distance as a fraction of the forearm
            (elbow-to-wrist) length; 0.37 reaches the palm centre (segment proportions of
            Winter, *Biomechanics and Motor Control of Human Movement*).
        g: Gravitational acceleration, m/s².
        analyzer_id: Name in verdicts and errors.
        metrics: Injected metrics sink.
    """

    def __init__(
        self,
        *,
        keypoints: str = "pose",
        tracks: str = "tracks",
        output: str = "flights",
        event_type: str = "flight",
        ground_window_s: float = 0.3,
        takeoff_rise: float = 0.06,
        contact_rise: float = 0.02,
        landing_stop_ratio: float = 0.3,
        landing_confirm: int = 2,
        speed_span_s: float = 0.03,
        min_flight_s: float = 0.2,
        max_flight_s: float = 1.2,
        max_gap_s: float = 0.1,
        min_coverage: float = 0.6,
        confirmed_only: bool = True,
        stature_m: float | None = None,
        ankle_height_m: float = 0.1,
        hand_extension: float = 0.37,
        camera: Camera | None = None,
        camera_file: str | None = None,
        g: float = G,
        analyzer_id: str = "flight_phases",
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if not 0.0 < contact_rise < takeoff_rise < 1.0:
            raise ConfigError("flight_phases: need 0 < contact_rise < takeoff_rise < 1")
        if not 0.0 < landing_stop_ratio < 1.0:
            raise ConfigError("flight_phases: landing_stop_ratio must lie in (0, 1)")
        if landing_confirm < 1 or speed_span_s < 0:
            raise ConfigError("flight_phases: need landing_confirm >= 1 and speed_span_s >= 0")
        if not 0.0 < min_flight_s < max_flight_s:
            raise ConfigError("flight_phases: need 0 < min_flight_s < max_flight_s")
        if ground_window_s <= 0 or max_gap_s <= 0 or not 0.0 <= min_coverage <= 1.0:
            raise ConfigError("flight_phases: invalid window, gap, or coverage")
        if (stature_m is not None and stature_m <= 0) or g <= 0:
            raise ConfigError("flight_phases: stature_m and g must be positive")
        if ankle_height_m < 0 or hand_extension < 0:
            raise ConfigError("flight_phases: ankle_height_m and hand_extension must be >= 0")
        if camera is not None and camera_file is not None:
            raise ConfigError("flight_phases: give camera or camera_file, not both")
        if camera_file is not None:
            camera = load_camera(camera_file)
        self.analyzer_id = analyzer_id
        self._keypoints = keypoints
        self._tracks = tracks
        self._output = output
        self._event_type = event_type
        self._inputs = MappingProxyType({keypoints: "keypoints", tracks: "tracks"})
        self._outputs = MappingProxyType({output: "events"})
        self._window = ground_window_s
        self._takeoff = takeoff_rise
        self._contact = contact_rise
        self._stop_ratio = landing_stop_ratio
        self._confirm = landing_confirm
        self._span = speed_span_s
        self._min_flight = min_flight_s
        self._max_flight = max_flight_s
        self._max_gap = max_gap_s
        self._min_coverage = min_coverage
        self._confirmed_only = confirmed_only
        self._stature = stature_m
        self._ankle_h = ankle_height_m
        self._hand_ext = hand_extension
        self._camera = camera
        self._g = g
        self._metrics = metrics
        self._states: dict[int, _TrackState] = {}
        self._clock = ""

    @property
    def inputs(self) -> Mapping[str, str]:
        """The keypoints and their tracks."""
        return self._inputs

    @property
    def outputs(self) -> Mapping[str, str]:
        """One ``events`` output."""
        return self._outputs

    def update(self, item: AnalysisInput) -> Mapping[str, Result]:
        """Advance every tracked person by one observation; emit the flights that just landed."""
        pose = item.predictions[self._keypoints]
        tracks = item.predictions[self._tracks]
        if not isinstance(pose, KeypointsResult) or not isinstance(tracks, TracksResult):
            raise ContractViolation("flight_phases: inputs must be keypoints and tracks")
        if pose.skeleton != COCO17.name:
            raise ContractViolation(f"flight_phases: needs coco17, got {pose.skeleton!r}")
        if tracks.source_output != self._keypoints or len(tracks) != len(pose.boxes):
            raise ContractViolation("flight_phases: tracks do not describe the keypoints")
        self._clock = item.observation.t.clock
        t = item.observation.t.t_ns / 1e9
        com, coverage = centre_of_mass(pose.points, pose.valid)
        ankles_ok: NDArray[np.bool_] = np.all(pose.valid[:, _ANKLES], axis=1)
        foot_y = pose.points[:, _ANKLES, 1].max(axis=1)
        foot_mid = pose.points[:, _ANKLES].mean(axis=1)
        box_h = pose.boxes[:, 3] - pose.boxes[:, 1]
        (wrist_x, wrist_y), (hand_x, hand_y) = self._reach(pose)
        events: list[Event] = []
        for i, track_id in enumerate(tracks.track_ids.tolist()):
            if track_id < 0 or (self._confirmed_only and not tracks.confirmed[i]):
                continue
            state = self._states.setdefault(track_id, _TrackState(last_t=t))
            if ankles_ok[i] and coverage[i] >= self._min_coverage and box_h[i] > 0:
                sample = _Sample(
                    t,
                    float(foot_y[i]),
                    float(com[i, 1]),
                    float(box_h[i]),
                    float(coverage[i]),
                    float(wrist_y[i]),
                    float(hand_y[i]),
                    float(foot_mid[i, 0]),
                    float(foot_mid[i, 1]),
                    float(com[i, 0]),
                    float(wrist_x[i]),
                    float(hand_x[i]),
                )
                event = self._step(track_id, state, sample)
                if event is not None:
                    events.append(event)
        self._expire(t, final=item.final)
        return {self._output: EventsResult(events=tuple(events))}

    def _reach(self, pose: KeypointsResult) -> tuple[tuple[F64, F64], tuple[F64, F64]]:
        """Per person: image (x, y) of the higher valid wrist and of its hand (NaN if hidden)."""
        wrists = pose.points[:, _WRISTS].astype(np.float64)
        elbows = pose.points[:, _ELBOWS].astype(np.float64)
        ok = pose.valid[:, _WRISTS]
        side = np.argmin(np.where(ok, wrists[..., 1], np.inf), axis=1)
        n = np.arange(len(side))
        seen = np.any(ok, axis=1).reshape(-1, 1)
        wrist = np.where(seen, wrists[n, side], np.nan)
        elbow_ok = pose.valid[n, np.array(_ELBOWS)[side]][:, None]
        hand = np.where(elbow_ok, wrist + self._hand_ext * (wrist - elbows[n, side]), wrist)
        return (wrist[:, 0], wrist[:, 1]), (hand[:, 0], hand[:, 1])

    def _step(self, track_id: int, state: _TrackState, sample: _Sample) -> Event | None:
        if state.flight is not None and sample.t - state.last_t > self._max_gap:
            self._abandon(state, "gap")
        state.last_t = sample.t
        flight = state.flight
        if flight is None:
            self._grounded(state, sample)
            return None
        flight.samples.append(sample)
        flight.apex_y = min(flight.apex_y, sample.foot_y)
        speed = self._foot_speed(flight.samples)
        descended = sample.foot_y - flight.apex_y >= 0.5 * (flight.ground - flight.apex_y)
        if descended and flight.peak_descent > 0 and speed < self._stop_ratio * flight.peak_descent:
            flight.stopped += 1
            if flight.stopped >= self._confirm:
                return self._land(track_id, state, flight)
        else:
            flight.stopped = 0
            if descended:
                flight.peak_descent = max(flight.peak_descent, speed)
        if sample.t - flight.takeoff_t > self._max_flight:
            self._abandon(state, "too_long")
        return None

    def _foot_speed(self, samples: list[_Sample]) -> float:
        """Downward foot speed (px/s) over the last ``speed_span_s`` (at least one frame)."""
        if len(samples) < 2:
            return 0.0
        last = samples[-1]
        for earlier in reversed(samples[:-1]):
            if last.t - earlier.t >= self._span:
                break
        return (last.foot_y - earlier.foot_y) / max(last.t - earlier.t, 1e-9)

    def _land(self, track_id: int, state: _TrackState, flight: _Flight) -> Event | None:
        """Close a flight whose foot has stopped: time the landing at the landing row."""
        settled = flight.samples[-self._confirm :]
        row = float(np.median([s.foot_y for s in settled]))
        level = row - self._contact * flight.box_h
        k = len(flight.samples) - 1
        while k > 0 and flight.samples[k - 1].foot_y >= level:
            k -= 1
        state.flight = None
        state.grounded = deque(flight.samples[k:])
        if k == 0:
            self._abandon(state, "no_landing")
            return None
        landing_t, _ = _crossing(flight.samples[k - 1], flight.samples[k], level)
        landing_foot = _planted(settled)
        flight.samples = flight.samples[: k + 1]  # airborne samples, then the first on the ground
        return self._finish(track_id, flight, landing_t, landing_foot)

    def _grounded(self, state: _TrackState, sample: _Sample) -> None:
        history = state.grounded
        while history and sample.t - history[0].t > self._window:
            history.popleft()
        if len(history) >= 3 and sample.t - history[0].t >= self._window / 2:
            ground = float(np.median([s.foot_y for s in history]))
            box_h = float(np.median([s.box_h for s in history]))
            if ground - sample.foot_y > self._takeoff * box_h:
                self._take_off(state, sample, ground, box_h)
                return
        history.append(sample)

    def _take_off(self, state: _TrackState, sample: _Sample, ground: float, box_h: float) -> None:
        """Start a flight at the last contact-level crossing before ``sample``."""
        level = ground - self._contact * box_h
        path = [*state.grounded, sample]
        start = len(path) - 1
        while start > 0 and path[start - 1].foot_y < level:
            start -= 1
        if start == 0:  # already above contact level for the whole window: no clean take-off
            self._metrics.count(
                "analysis.flights.rejected", analyzer=self.analyzer_id, reason="no_takeoff"
            )
            state.grounded = deque([sample])
            return
        takeoff_t, com_y = _crossing(path[start - 1], path[start], level)
        planted = _planted(path[:start]) if start > 0 else _planted(path[:1])
        state.flight = _Flight(takeoff_t, com_y, ground, box_h, path[start:], planted)
        state.grounded = deque()

    def _finish(
        self, track_id: int, flight: _Flight, landing_t: float, landing_foot: tuple[float, float]
    ) -> Event | None:
        duration = landing_t - flight.takeoff_t
        airborne = flight.samples[:-1]  # the landing sample is already on the ground
        if duration < self._min_flight or len(airborne) < 5:
            self._metrics.count(
                "analysis.flights.rejected", analyzer=self.analyzer_id, reason="short"
            )
            return None
        try:
            fit = fit_ballistic([s.t for s in airborne], [s.com_y for s in airborne], g=self._g)
        except ContractViolation:
            self._metrics.count(
                "analysis.flights.rejected", analyzer=self.analyzer_id, reason="not_ballistic"
            )
            return None
        dt = float(np.median(np.diff([s.t for s in flight.samples])))
        height = flight_time_height(duration, g=self._g)
        com_rise = flight.com_takeoff_y - fit.apex_y
        foot_rise = flight.ground - min(s.foot_y for s in airborne)
        scale = fit.pixels_per_metre
        values = {
            "com_apex_height_gravity_m": (flight.ground - fit.apex_y) / scale + self._ankle_h,
            "com_apex_above_ground_px": flight.ground - fit.apex_y,
            "apex_t_s": fit.apex_t,
            "flight_time_s": duration,
            "height_flight_time_m": height,
            "gravity_px_per_m": scale,
            "com_rise_px": com_rise,
            "com_rise_gravity_m": com_rise / scale,
            "foot_rise_px": foot_rise,
            "foot_rise_gravity_m": foot_rise / scale,
            "apex_after_takeoff_s": fit.apex_t - flight.takeoff_t,
            "fit_residual_px": fit.residual_px,
            "box_height_px": flight.box_h,
            "coverage_min": min(s.coverage for s in airborne),
        }
        units = {
            "com_apex_height_gravity_m": "m",
            "com_apex_above_ground_px": "px",
            "apex_t_s": "s",
            "flight_time_s": "s",
            "height_flight_time_m": "m",
            "gravity_px_per_m": "px/m",
            "com_rise_px": "px",
            "com_rise_gravity_m": "m",
            "foot_rise_px": "px",
            "foot_rise_gravity_m": "m",
            "apex_after_takeoff_s": "s",
            "fit_residual_px": "px",
            "box_height_px": "px",
            "coverage_min": "1",
        }
        reach = [s for s in airborne if np.isfinite(s.wrist_y)]
        wrist_top = min(reach, key=lambda s: s.wrist_y) if reach else None
        hand_top = min(reach, key=lambda s: s.hand_y) if reach else None
        if wrist_top is not None and hand_top is not None:
            values["wrist_peak_height_gravity_m"] = (
                flight.ground - wrist_top.wrist_y
            ) / scale + self._ankle_h
            values["hand_peak_height_gravity_m"] = (
                flight.ground - hand_top.hand_y
            ) / scale + self._ankle_h
            values["hand_peak_after_takeoff_s"] = hand_top.t - flight.takeoff_t
            units["wrist_peak_height_gravity_m"] = "m"
            units["hand_peak_height_gravity_m"] = "m"
            units["hand_peak_after_takeoff_s"] = "s"
        if self._camera is not None:
            world = self._world_heights(flight, landing_t, landing_foot, fit, wrist_top, hand_top)
            values.update(world)
            units.update(dict.fromkeys(world, "m"))
        if self._stature is not None:
            values["scale_gravity_over_stature"] = scale / (flight.box_h / self._stature)
            units["scale_gravity_over_stature"] = "1"
        # One frame interval per end bounds the timing error of the contact crossings.
        uncertainty = {
            "flight_time_s": dt,
            "height_flight_time_m": self._g * duration * dt / 4,
        }
        self._metrics.count("analysis.flights.detected", analyzer=self.analyzer_id)
        return Event(
            event_type=self._event_type,
            track_id=track_id,
            t_start=self._timestamp(flight.takeoff_t),
            t_end=self._timestamp(landing_t),
            values=values,
            units=units,
            uncertainty=uncertainty,
        )

    def _world_heights(
        self,
        flight: _Flight,
        landing_t: float,
        landing_foot: tuple[float, float],
        fit: BallisticFit,
        wrist_top: _Sample | None,
        hand_top: _Sample | None,
    ) -> dict[str, float]:
        """Heights above the floor in world coordinates, above the interpolated floor position."""
        camera = self._camera
        assert camera is not None
        try:
            feet = camera.on_plane([list(flight.planted), list(landing_foot)], z=self._ankle_h)
        except ContractViolation:
            self._metrics.count(
                "analysis.flights.no_world_height", analyzer=self.analyzer_id, reason="feet"
            )
            return {}
        duration = landing_t - flight.takeoff_t

        def floor_at(t: float) -> F64:
            w = float(np.clip((t - flight.takeoff_t) / duration, 0.0, 1.0))
            position: F64 = feet[0, :2] + w * (feet[1, :2] - feet[0, :2])
            return position

        times = [s.t for s in flight.samples[:-1]]
        com_x = float(np.interp(fit.apex_t, times, [s.com_x for s in flight.samples[:-1]]))
        points = [((com_x, fit.apex_y), fit.apex_t)]
        names = ["com_apex_height_m"]
        if wrist_top is not None and hand_top is not None:
            points += [
                ((wrist_top.wrist_x, wrist_top.wrist_y), wrist_top.t),
                ((hand_top.hand_x, hand_top.hand_y), hand_top.t),
            ]
            names += ["wrist_peak_height_m", "hand_peak_height_m"]
        try:
            world = camera.on_vertical([p for p, _ in points], [floor_at(t) for _, t in points])
        except ContractViolation:
            self._metrics.count(
                "analysis.flights.no_world_height", analyzer=self.analyzer_id, reason="ray"
            )
            return {}
        values = {name: float(z) for name, z in zip(names, world[:, 2], strict=True)}
        values["takeoff_to_landing_m"] = float(np.linalg.norm(feet[1, :2] - feet[0, :2]))
        return values

    def _timestamp(self, t: float) -> Timestamp:
        return Timestamp(round(t * 1e9), self._clock)

    def _abandon(self, state: _TrackState, reason: str) -> None:
        state.flight = None
        state.grounded = deque()
        self._metrics.count("analysis.flights.rejected", analyzer=self.analyzer_id, reason=reason)

    def _expire(self, t: float, *, final: bool) -> None:
        for track_id, state in list(self._states.items()):
            unseen = t - state.last_t
            if state.flight is not None and (final or unseen > self._max_gap):
                self._abandon(state, "stream_end" if final else "lost")
            if final or unseen > self._max_flight:
                del self._states[track_id]


ANALYZERS.add("flight_phases", FlightPhases)

"""Arm swings of tracked people: peak wrist speed (F4) and hand reach at contact (F3), ADR-0002 S2.

A swing is a stretch in which a wrist moves faster than ``min_speed_mps`` and, at some point, is
above its shoulder (an overhand hit: spike, serve). Its event carries:

- ``peak_wrist_speed_mps`` (F4): the highest wrist speed of the swing;
- ``hand_reach_height_m`` (F3, contact proxy): the highest hand position during the fast part,
  above the floor. Without the ball the contact instant is not observed; on overhand serves the
  peak speed comes about 10 ms before the highest reach (SportsPose 3D, #104), so the reach of the
  fast part stands in for the contact height. The ball (F6) will time the contact.

Positions are in world coordinates (calibrated camera, D-054): the person's floor position is the
ankles' midpoint back-projected at ``ankle_height_m`` (median over ``floor_window_s``), and every
arm joint is placed on the vertical plane through it that faces the camera. One view therefore sees
the swing's component across the line of sight only, and an arm reaching toward or away from the
camera is placed on the body plane, which scales its motion by the depth difference: a swing in
the line of sight is approximate until 3D lifting (ADR-0002 S2). Speed is measured over at least
``speed_span_s`` against keypoint jitter (50 ms: the best trade-off on SportsPose serves, #104),
so it is a lower bound of the instantaneous peak; keypoint jitter still raises it (+24 % with
RTMPose-m there).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from visionarch.modules.analysis.flight import load_camera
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
from visionarch.shared.ops.geometry import F64, Camera

_K = COCO17.keypoints
_SIDES = (
    ("left", _K.index("left_shoulder"), _K.index("left_elbow"), _K.index("left_wrist")),
    ("right", _K.index("right_shoulder"), _K.index("right_elbow"), _K.index("right_wrist")),
)
_ANKLES = [_K.index("left_ankle"), _K.index("right_ankle")]


@dataclass(slots=True)
class _Swing:
    start_t: float
    peak_speed: float = 0.0
    peak_t: float = 0.0
    reach: float = -np.inf
    reach_t: float = 0.0
    wrist_reach: float = -np.inf
    overhead: bool = False
    samples: int = 0
    last_t: float = 0.0


@dataclass(slots=True)
class _Arm:
    history: deque[tuple[float, F64]] = field(default_factory=deque)  # (t, wrist world)
    swing: _Swing | None = None


@dataclass(slots=True)
class _Track:
    floor: deque[tuple[float, F64]] = field(default_factory=deque)
    arms: dict[str, _Arm] = field(default_factory=dict)
    last_t: float = 0.0


class ArmSwing:
    """Detects overhand arm swings and measures them in metres (one ``events`` output).

    Args:
        keypoints: Named ``keypoints`` output (COCO17).
        tracks: Named ``tracks`` output whose ids refer to ``keypoints``.
        output: Name of the produced ``events`` output.
        event_type: Event type of a swing.
        camera: Calibrated camera of the keypoints' image (world z up, metres).
        camera_file: The same camera as a JSON file (``visionarch-data calibrate``).
        min_speed_mps: Wrist speed that makes a swing.
        speed_span_s: Shortest time over which a speed is measured.
        floor_window_s: Recent past over which the floor position is the median.
        ankle_height_m: Height of the ankle keypoint above the floor.
        hand_extension: Wrist-to-hand-contact distance as a fraction of the forearm.
        min_samples: Fewest fast samples of a swing.
        max_gap_s: Longest stretch without the arm before a swing is closed.
        keypoint_threshold: Least keypoint score to use a joint.
        confirmed_only: Use only confirmed tracks.
        analyzer_id: Name in metrics and errors.
        metrics: Injected metrics sink.
    """

    def __init__(
        self,
        *,
        keypoints: str = "pose",
        tracks: str = "tracks",
        output: str = "swings",
        event_type: str = "swing",
        camera: Camera | None = None,
        camera_file: str | None = None,
        min_speed_mps: float = 3.0,
        speed_span_s: float = 0.05,
        floor_window_s: float = 0.3,
        ankle_height_m: float = 0.1,
        hand_extension: float = 0.37,
        min_samples: int = 3,
        max_gap_s: float = 0.1,
        keypoint_threshold: float = 0.3,
        confirmed_only: bool = True,
        analyzer_id: str = "arm_swing",
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if (camera is None) == (camera_file is None):
            raise ConfigError("arm_swing: needs exactly one of camera or camera_file")
        if min_speed_mps <= 0 or speed_span_s < 0 or floor_window_s <= 0 or max_gap_s <= 0:
            raise ConfigError("arm_swing: speeds, spans, and windows must be positive")
        if ankle_height_m < 0 or hand_extension < 0 or min_samples < 1:
            raise ConfigError("arm_swing: invalid ankle height, hand extension, or min_samples")
        self.analyzer_id = analyzer_id
        self._camera: Camera = camera if camera is not None else load_camera(str(camera_file))
        self._keypoints = keypoints
        self._tracks = tracks
        self._output = output
        self._event_type = event_type
        self._inputs = MappingProxyType({keypoints: "keypoints", tracks: "tracks"})
        self._outputs = MappingProxyType({output: "events"})
        self._min_speed = min_speed_mps
        self._span = speed_span_s
        self._floor_window = floor_window_s
        self._ankle_h = ankle_height_m
        self._hand_ext = hand_extension
        self._min_samples = min_samples
        self._max_gap = max_gap_s
        self._threshold = keypoint_threshold
        self._confirmed_only = confirmed_only
        self._metrics = metrics
        self._states: dict[int, _Track] = {}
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
        """Advance every tracked person by one observation; emit the swings that just ended."""
        pose = item.predictions[self._keypoints]
        tracks = item.predictions[self._tracks]
        if not isinstance(pose, KeypointsResult) or not isinstance(tracks, TracksResult):
            raise ContractViolation("arm_swing: inputs must be keypoints and tracks")
        if pose.skeleton != COCO17.name:
            raise ContractViolation(f"arm_swing: needs coco17, got {pose.skeleton!r}")
        if tracks.source_output != self._keypoints or len(tracks) != len(pose.boxes):
            raise ContractViolation("arm_swing: tracks do not describe the keypoints")
        self._clock = item.observation.t.clock
        t = item.observation.t.t_ns / 1e9
        ok = pose.valid & (pose.point_scores >= self._threshold)
        events: list[Event] = []
        for i, track_id in enumerate(tracks.track_ids.tolist()):
            if track_id < 0 or (self._confirmed_only and not tracks.confirmed[i]):
                continue
            state = self._states.setdefault(track_id, _Track())
            state.last_t = t
            events += self._step(track_id, state, t, pose.points[i].astype(np.float64), ok[i])
        for track_id, state in list(self._states.items()):
            if item.final or t - state.last_t > self._max_gap:
                for side, arm in state.arms.items():
                    event = self._close(track_id, side, arm)
                    if event is not None:
                        events.append(event)
                del self._states[track_id]
        return {self._output: EventsResult(events=tuple(events))}

    def _floor(self, state: _Track, t: float, points: F64, ok: np.ndarray) -> F64 | None:
        if ok[_ANKLES].all():
            mid = points[_ANKLES].mean(axis=0)
            try:
                floor = self._camera.on_plane(mid[None], z=self._ankle_h)[0, :2]
            except ContractViolation:
                floor = None
            if floor is not None:
                state.floor.append((t, floor))
        while state.floor and t - state.floor[0][0] > self._floor_window:
            state.floor.popleft()
        if not state.floor:
            return None
        return np.median(np.array([f for _, f in state.floor]), axis=0)  # type: ignore[no-any-return]

    def _step(
        self, track_id: int, state: _Track, t: float, points: F64, ok: np.ndarray
    ) -> list[Event]:
        floor = self._floor(state, t, points, ok)
        events: list[Event] = []
        for side, shoulder, elbow, wrist in _SIDES:
            arm = state.arms.setdefault(side, _Arm())
            if floor is None or not ok[[shoulder, elbow, wrist]].all():
                if arm.swing is not None and t - arm.swing.last_t > self._max_gap:
                    event = self._close(track_id, side, arm)
                    if event is not None:
                        events.append(event)
                continue
            image = points[[shoulder, elbow, wrist]]
            try:
                world = self._camera.on_facing_plane(image, np.repeat(floor[None], 3, axis=0))
            except ContractViolation:
                continue
            w_shoulder, w_elbow, w_wrist = world
            hand_z = float(w_wrist[2] + self._hand_ext * (w_wrist[2] - w_elbow[2]))
            arm.history.append((t, w_wrist))
            while len(arm.history) > 2 and t - arm.history[1][0] >= self._span:
                arm.history.popleft()
            t0, p0 = arm.history[0]
            if t - t0 < self._span or t == t0:
                continue
            speed = float(np.linalg.norm(w_wrist - p0) / (t - t0))
            if speed >= self._min_speed:
                swing = arm.swing or _Swing(start_t=t0)
                arm.swing = swing
                swing.samples += 1
                swing.last_t = t
                swing.overhead |= bool(w_wrist[2] > w_shoulder[2])
                if speed > swing.peak_speed:
                    swing.peak_speed, swing.peak_t = speed, (t + t0) / 2
                if hand_z > swing.reach:
                    swing.reach, swing.reach_t = hand_z, t
                swing.wrist_reach = max(swing.wrist_reach, float(w_wrist[2]))
            elif arm.swing is not None:
                event = self._close(track_id, side, arm)
                if event is not None:
                    events.append(event)
        return events

    def _close(self, track_id: int, side: str, arm: _Arm) -> Event | None:
        swing, arm.swing = arm.swing, None
        if swing is None:
            return None
        if not swing.overhead or swing.samples < self._min_samples:
            self._metrics.count(
                "analysis.swings.rejected",
                analyzer=self.analyzer_id,
                reason="not_overhead" if not swing.overhead else "short",
            )
            return None
        self._metrics.count("analysis.swings.detected", analyzer=self.analyzer_id)
        return Event(
            event_type=self._event_type,
            track_id=track_id,
            t_start=Timestamp(round(swing.start_t * 1e9), self._clock),
            t_end=Timestamp(round(swing.last_t * 1e9), self._clock),
            values={
                "peak_wrist_speed_mps": swing.peak_speed,
                "peak_t_s": swing.peak_t,
                "hand_reach_height_m": swing.reach,
                "wrist_reach_height_m": swing.wrist_reach,
                "reach_t_s": swing.reach_t,
                "right_arm": float(side == "right"),
            },
            units={
                "peak_wrist_speed_mps": "m/s",
                "peak_t_s": "s",
                "hand_reach_height_m": "m",
                "wrist_reach_height_m": "m",
                "reach_t_s": "s",
                "right_arm": "1",
            },
        )


ANALYZERS.add("arm_swing", ArmSwing)

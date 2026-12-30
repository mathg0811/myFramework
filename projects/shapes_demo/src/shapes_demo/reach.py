"""Closed loop: a camera above a table, a pointer that moves in x and y, and its policy."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from shapes_demo.scenes import FPS, HEIGHT, SHAPES, WIDTH, Shape, draw
from visionarch.modules.reasoning import forecast
from visionarch.shared.types import (
    Action,
    Array,
    Clock,
    Head,
    Observation,
    ShieldedAction,
    State,
    Step,
    Stream,
    StreamKind,
    Timestamp,
)

METRES_PER_PX = 0.005


class ReachSim:
    """Source and actuator at once. Time advances by one frame per read."""

    source_id = "reach_sim"
    target = Shape(0, 11.0, (40.0, 30.0), (0.9, 0.5), (220, 60, 40))

    def __init__(self, frames: int, seed: int = 0, dark_frames: tuple[int, int] = (0, 0)) -> None:
        self._rng, self._frames = np.random.default_rng(seed), frames
        self._covered = range(*dark_frames)  # someone covers the lens
        self._other = Shape(1, 10.0, (110.0, 60.0), (-0.6, 0.4), (40, 90, 220))
        self._position = np.array([0.1, 0.1])
        self._frame = -1

    def read(self) -> Observation | None:
        """Advance one frame and look."""
        if self._frame + 1 >= self._frames:
            return None
        self._frame += 1
        image = draw((self.target, self._other), self._frame, False, self._rng)
        if self._frame in self._covered:
            image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        t = self.now()
        joints = Stream(StreamKind.VECTOR, t, self._position.copy(), names=("x_m", "y_m"))
        streams = {"image": Stream(StreamKind.IMAGE, t, image), "joints": joints}
        return Observation(self.source_id, self._frame, t, streams)

    def close(self) -> None:
        """Nothing to release."""

    def position(self) -> Array:
        """Where the pointer is."""
        return self._position.copy()

    def now(self) -> Timestamp:
        """Simulated time."""
        return Timestamp(round(self._frame * 1e9 / FPS), Clock.SIM)

    def apply(self, action: ShieldedAction) -> None:
        """Reach the command within one frame."""
        assert action.command is not None
        self._position = np.array(action.command.values[-1])

    def halt(self) -> None:
        """Stay."""


class ConstantVelocity:
    """World model: every tracked box keeps moving as it did between the last two steps."""

    def __init__(self) -> None:
        self._seen: dict[int, tuple[Timestamp, Array]] = {}
        self._speed: dict[int, Array] = {}

    def observe(self, state: State) -> None:
        """Learn the present speeds."""
        head = state.values["shape_tracks"]
        for number, box in zip(head.arrays["track_id"], head.arrays["xyxy_px"], strict=True):
            before = self._seen.get(int(number))
            if before is not None and (passed := state.t.seconds_since(before[0])) > 0:
                new = (box - before[1]) / passed
                old = self._speed.get(int(number), new)
                self._speed[int(number)] = 0.7 * old + 0.3 * new
            self._seen[int(number)] = (state.t, box)

    def predict(self, state: State, action: Action | None, horizon_s: float) -> State:
        """The state after a while; the pointer does not push anything."""
        head = state.values["shape_tracks"]
        still = np.zeros(4)
        speeds = [self._speed.get(int(n), still) for n in head.arrays["track_id"]]
        moved = head.arrays["xyxy_px"] + np.array(speeds).reshape(-1, 4) * horizon_s
        values = {
            **state.values,
            "shape_tracks": replace(head, arrays={**head.arrays, "xyxy_px": moved}),
        }
        return State(state.t, values, state.horizon_s + horizon_s, "constant_velocity@1")


class FollowPolicy:
    """Points at where the best shape of one kind will be in the next frame."""

    def __init__(self, shape: str, min_score: float = 0.4) -> None:
        self._kind, self._min_score = SHAPES.index(shape), min_score
        self._world = ConstantVelocity()

    def propose(self, state: State, step: Step) -> Action | None:
        """No target in sight means no proposal; the loop then halts."""
        if "shape_tracks" not in state.values:
            return None
        self._world.observe(state)
        ahead: Head = forecast(state, None, 1 / FPS, self._world).values["shape_tracks"]
        wanted = (ahead.arrays["class_id"] == self._kind) & (
            ahead.arrays["score"] >= self._min_score
        )
        if not wanted.any():
            return None
        best = np.argmax(np.where(wanted, ahead.arrays["score"], -1))
        box = ahead.arrays["xyxy_px"][best]
        goal = (box[:2] + box[2:]) / 2 * METRES_PER_PX
        return Action("table", state.t, goal[None].astype(np.float64), 1 / FPS, 2 / FPS)

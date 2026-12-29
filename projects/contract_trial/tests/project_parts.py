"""Stands for the package of a project; it imports only public framework symbols."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from visionarch_trial.shared.types import Event, Head, Step


@dataclass
class BallHeight:
    """Counts frames in which the ball is higher than a line."""

    line_px: float
    analyzer_id: str = "ball_height"
    needs: tuple[str, ...] = ("ball",)
    gives: tuple[str, ...] = ("ball_above",)

    def start(self) -> object:
        return None

    def update(
        self, step: Step, values: Mapping[str, Head], memory: object
    ) -> tuple[object, Mapping[str, Head], tuple[Event, ...]]:
        above = values["ball"].arrays["xyxy_px"][:, 1] < self.line_px
        head = Head("vector", {"values": above.astype(np.float64)})
        return None, {"ball_above": head}, ()

    def finish(self, memory: object) -> tuple[Event, ...]:
        return ()

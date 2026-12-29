"""What the evaluation module needs from adapters."""

from __future__ import annotations

from typing import Protocol

from visionarch_trial.shared.types import Case


class MetricPort(Protocol):
    """One metric family, for example COCO average precision."""

    def compute(self, cases: tuple[Case, ...]) -> dict[str, float]:
        """Named values over all cases."""
        ...

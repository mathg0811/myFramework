"""Safety rules of this project."""

from __future__ import annotations

import numpy as np

from visionarch.modules.safety import Checked
from visionarch.shared.types import Level, Observation, Prediction, Step, Verdict


class UsableImage:
    """Rejects every head when the image has almost no contrast, for example a covered lens.

    A model still answers on such an image, and its boxes look normal.
    """

    rule_id = "usable_image"

    def __init__(self, min_std: float) -> None:
        self._min_std = min_std

    def apply(
        self, prediction: Prediction, observation: Observation, history: tuple[Step, ...]
    ) -> Checked:
        """One verdict per head, or none."""
        spread = float(np.std(np.asarray(observation.streams["image"].data)))
        if spread >= self._min_std:
            return Checked(prediction, ())
        reason = f"contrast {spread:.1f} is below {self._min_std}"
        verdicts = tuple(
            Verdict(Level.REJECT, self.rule_id, head, reason) for head in prediction.heads
        )
        return Checked(prediction, verdicts)

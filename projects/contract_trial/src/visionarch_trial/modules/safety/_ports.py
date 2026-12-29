"""What the safety module needs from rules, built in or supplied by a project."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from visionarch_trial.shared.types import Observation, Prediction, Step

if TYPE_CHECKING:
    from visionarch_trial.modules.safety.api import Checked


class RulePort(Protocol):
    """One rule. It may refine a prediction, and it says why."""

    @property
    def rule_id(self) -> str:
        """Unique name, used in verdicts."""
        ...

    def apply(
        self, prediction: Prediction, observation: Observation, history: tuple[Step, ...]
    ) -> Checked:
        """The prediction, refined or not, and the verdicts."""
        ...

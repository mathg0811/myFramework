from dataclasses import dataclass

import numpy as np
import pytest

from tests_helpers import TWO_BOXES, person
from visionarch_trial.adapters.fakes import camera
from visionarch_trial.modules.inference import predict
from visionarch_trial.modules.safety import (
    Checked,
    FallbackPlan,
    check,
    check_plan,
    react,
    shield,
)
from visionarch_trial.shared.errors import (
    ContractViolationError,
    DependencyTimeoutError,
    InvalidInputError,
    InvalidOutputError,
)
from visionarch_trial.shared.types import (
    Action,
    ActionSpace,
    Clock,
    Level,
    Observation,
    Prediction,
    Reaction,
    Step,
    StepStatus,
    Timestamp,
    Verdict,
)

SPACE = ActionSpace("arm", ("joint",), ("rad",), np.array([-1.0]), np.array([1.0]), np.array([2.0]))


def at(ms: int) -> Timestamp:
    return Timestamp(ms * 1_000_000, Clock.SIM)


def move(*values: float, space: str = "arm") -> Action:
    return Action(space, at(0), np.array(values)[:, None], step_s=0.1, valid_s=0.2)


@dataclass
class RejectPerson:
    rule_id: str = "no_person"
    seen: int = -1

    def apply(
        self, prediction: Prediction, observation: Observation, history: tuple[Step, ...]
    ) -> Checked:
        self.seen = len(history)
        return Checked(prediction, (Verdict(Level.REJECT, self.rule_id, "person", "test"),))


@pytest.mark.contract
def test_rejected_head_is_removed_and_held_steps_are_not_history() -> None:
    frame = camera("a", 2)
    found = predict(person(TWO_BOXES), (frame,))[0]
    history = (
        Step(camera("a", 0), StepStatus.NEW, found),
        Step(camera("a", 1), StepStatus.HELD, found),
    )
    rule = RejectPerson()
    result = check(found, frame, history, (rule,))
    assert not result.prediction.heads
    assert rule.seen == 1


@pytest.mark.contract
def test_reactions() -> None:
    plan = FallbackPlan(2, Reaction.HOLD, Reaction.MISS, Reaction.STOP, hold_max_age_s=0.5)
    late = DependencyTimeoutError("late")
    assert react(late, 1, 0.1, plan) is Reaction.RETRY
    assert react(late, 2, 0.1, plan) is Reaction.HOLD
    assert react(late, 2, 0.6, plan) is Reaction.MISS
    assert react(late, 2, None, plan) is Reaction.MISS
    assert react(InvalidOutputError("nan"), 1, 0.1, plan) is Reaction.MISS
    assert react(ContractViolationError("bug"), 1, 0.1, plan) is Reaction.STOP


@pytest.mark.contract
def test_plan_that_cannot_work_is_refused() -> None:
    for bad in (
        FallbackPlan(1, Reaction.SWITCH, Reaction.MISS, Reaction.STOP),
        FallbackPlan(1, Reaction.HOLD, Reaction.MISS, Reaction.STOP),
        FallbackPlan(1, Reaction.RETRY, Reaction.MISS, Reaction.STOP),
    ):
        with pytest.raises(InvalidInputError):
            check_plan(bad, has_spare=False)


@pytest.mark.contract
def test_shield_limits_rate_then_rejects_what_it_cannot_trust() -> None:
    limited = shield(move(5.0, 5.0), SPACE, np.array([0.0]), at(10))
    assert limited.command is not None
    np.testing.assert_allclose(limited.command.values[:, 0], [0.2, 0.4])
    assert limited.verdicts[0].level is Level.FLAG
    assert shield(move(0.1), SPACE, np.array([0.0]), at(10)).verdicts[0].level is Level.ACCEPT
    for action, now in (
        (move(np.nan), at(10)),
        (move(0.1), at(300)),
        (move(0.1, space="leg"), at(10)),
    ):
        assert shield(action, SPACE, np.array([0.0]), now).command is None

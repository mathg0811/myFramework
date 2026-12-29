"""Public entry point of the safety module."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from visionarch_trial.modules.safety._ports import RulePort
from visionarch_trial.shared.errors import (
    DependencyFailureError,
    DependencyTimeoutError,
    DependencyUnavailableError,
    InvalidInputError,
    InvalidOutputError,
    VisionArchError,
)
from visionarch_trial.shared.types import (
    Action,
    ActionSpace,
    Array,
    Level,
    Observation,
    Prediction,
    Reaction,
    ShieldedAction,
    Step,
    StepStatus,
    Timestamp,
    Verdict,
)


@dataclass(frozen=True, slots=True, eq=False)
class Checked:
    """A prediction after all rules, with every judgement made on the way."""

    prediction: Prediction
    verdicts: tuple[Verdict, ...]


@dataclass(frozen=True, slots=True)
class FallbackPlan:
    """What to do after each group of errors, and for how long to hold. No hidden defaults."""

    max_attempts: int
    on_transient: Reaction  # timeouts and transient failures, once attempts are used up
    on_invalid_output: Reaction
    on_unavailable: Reaction
    hold_max_age_s: float = 0.0


def check(
    prediction: Prediction,
    observation: Observation,
    history: tuple[Step, ...],
    rules: tuple[RulePort, ...],
) -> Checked:
    """Apply rules in order; a rejected head is removed. Rules see NEW steps only."""
    fresh = tuple(step for step in history if step.status is StepStatus.NEW)
    verdicts: list[Verdict] = []
    for rule in rules:
        result = rule.apply(prediction, observation, fresh)
        rejected = {v.target for v in result.verdicts if v.level is Level.REJECT}
        heads = {n: h for n, h in result.prediction.heads.items() if n not in rejected}
        prediction = replace(result.prediction, heads=heads)
        verdicts.extend(result.verdicts)
    return Checked(prediction, tuple(verdicts))


def check_plan(plan: FallbackPlan, has_spare: bool) -> None:
    """Reject a fallback plan that cannot work, before any data flows."""
    used = {plan.on_transient, plan.on_invalid_output, plan.on_unavailable}
    if Reaction.SWITCH in used and not has_spare:
        raise InvalidInputError("SWITCH needs a spare predictor")
    if Reaction.HOLD in used and not plan.hold_max_age_s > 0:
        raise InvalidInputError("HOLD needs hold_max_age_s > 0")
    if Reaction.RETRY in used or plan.max_attempts < 1:
        raise InvalidInputError("retries are set by max_attempts >= 1 only")


def react(
    error: VisionArchError, attempt: int, held_age_s: float | None, plan: FallbackPlan
) -> Reaction:
    """Choose what execution does next. attempt starts at 1; held_age_s is None without a hold."""
    if isinstance(error, DependencyTimeoutError | DependencyFailureError):
        if attempt < plan.max_attempts:
            return Reaction.RETRY
        choice = plan.on_transient
    elif isinstance(error, InvalidOutputError):
        choice = plan.on_invalid_output
    elif isinstance(error, DependencyUnavailableError):
        choice = plan.on_unavailable
    else:
        return Reaction.STOP
    if choice is Reaction.HOLD and (held_age_s is None or held_age_s > plan.hold_max_age_s):
        return Reaction.MISS
    return choice


def shield(action: Action, space: ActionSpace, current: Array, now: Timestamp) -> ShieldedAction:
    """Limit a proposal to its space and rates, or reject it. current is the present position."""
    if current.shape != (len(space.names),):
        raise InvalidInputError(f"current has shape {current.shape}")
    reason = ""
    if action.space != space.name or action.values.shape[1] != len(space.names):
        reason = f"action is not of space {space.name!r}"
    elif not (np.all(np.isfinite(action.values)) and np.all(np.isfinite(current))):
        reason = "values are not finite"
    elif not 0 <= now.seconds_since(action.t) <= action.valid_s:
        reason = "proposal has expired or lies in the future"
    if reason:
        return ShieldedAction(None, (Verdict(Level.REJECT, "shield", action.space, reason),))
    limit = space.max_rate_per_s * action.step_s
    safe, last = np.empty_like(action.values, dtype=np.float64), np.asarray(current, np.float64)
    for row, wanted in enumerate(action.values):
        last = np.clip(np.clip(wanted, space.low, space.high), last - limit, last + limit)
        safe[row] = last
    changed = not np.allclose(safe, action.values)
    level, why = (Level.FLAG, "limited to range or rate") if changed else (Level.ACCEPT, "")
    return ShieldedAction(
        replace(action, values=safe), (Verdict(level, "shield", action.space, why),)
    )

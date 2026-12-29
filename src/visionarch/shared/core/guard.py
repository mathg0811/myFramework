"""Guardrails, action shield, and fallback contracts (`docs/ARCHITECTURE.md` §5.7).

Every model output passes guardrails before anything acts on it. Guardrails judge *plausibility* of
structurally valid results; every decision is an explicit :class:`Verdict` with reasons, never a
silent change.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from visionarch.shared.core.errors import ConfigError, ContractViolation, InferenceError
from visionarch.shared.core.observation import Observation
from visionarch.shared.core.registry import Registry
from visionarch.shared.core.results import ActionResult, ActionSpace, Prediction, Result
from visionarch.shared.core.types import Timestamp


class VerdictLevel(StrEnum):
    """Outcome of a guardrail check, ordered by severity."""

    PASS = "pass"
    FLAGGED = "flagged"
    REJECTED = "rejected"

    @property
    def severity(self) -> int:
        """0 = pass, 1 = flagged, 2 = rejected."""
        return _SEVERITY[self]


_SEVERITY = {VerdictLevel.PASS: 0, VerdictLevel.FLAGGED: 1, VerdictLevel.REJECTED: 2}


def worst(levels: Iterable[VerdictLevel]) -> VerdictLevel:
    """The most severe level; ``PASS`` for no levels."""
    return max(levels, key=lambda level: level.severity, default=VerdictLevel.PASS)


@dataclass(frozen=True, kw_only=True, eq=False)
class Verdict:
    """One guardrail decision about one named output.

    Attributes:
        level: Outcome.
        rule_id: The rule that decided.
        output: Name of the judged output in the prediction.
        reasons: Human-readable reasons; empty only for ``PASS``.
        refined: Replacement result when the rule refined it (e.g. removed low-confidence boxes).
    """

    level: VerdictLevel
    rule_id: str
    output: str
    reasons: tuple[str, ...] = ()
    refined: Result | None = None

    def __post_init__(self) -> None:
        if self.level is not VerdictLevel.PASS and not self.reasons:
            raise ContractViolation(
                f"verdict {self.level} from {self.rule_id!r} must state a reason"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data; a refined result is reported by the prediction."""
        return {
            "level": str(self.level),
            "rule_id": self.rule_id,
            "output": self.output,
            "reasons": list(self.reasons),
            "refined": self.refined is not None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Verdict:
        """Rebuild from :meth:`to_dict` output; the refined result itself is not serialized."""
        try:
            return cls(
                level=VerdictLevel(data["level"]),
                rule_id=str(data["rule_id"]),
                output=str(data["output"]),
                reasons=tuple(str(r) for r in data.get("reasons", ())),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ContractViolation(f"invalid serialized verdict: {exc}") from None


@dataclass(frozen=True, kw_only=True, eq=False)
class HistoryEntry:
    """The accepted prediction of an earlier observation of the same source (temporal rules).

    Attributes:
        obs_id: Id of that observation.
        t: Its reference time; temporal rules derive velocities from it (P3).
        prediction: What the guard stage accepted for it.
    """

    obs_id: int
    t: Timestamp
    prediction: Prediction


@dataclass(frozen=True, kw_only=True, eq=False)
class GuardContext:
    """What a guardrail may look at besides the result itself.

    Attributes:
        observation: The input (image sizes, timestamps, streams).
        history: Earlier accepted predictions of the same source with their times, oldest first.
        model_id: Model that produced the result.
    """

    observation: Observation
    model_id: str
    history: Sequence[HistoryEntry] = ()


class Guardrail(Protocol):
    """A plausibility rule for some result kinds.

    Attributes:
        rule_id: Stable identifier, referenced by failure modes (`docs/FAILURE_MODES.md`).
        applies_to: Result kinds this rule checks.
    """

    rule_id: str
    applies_to: frozenset[str]

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Judge one named output."""
        ...


class ActionShield(Protocol):
    """Mandatory safety layer for action outputs (principle P2): clamp, rate-limit, or reject.

    Attributes:
        space: The action space it enforces.
    """

    space: ActionSpace

    def enforce(self, action: ActionResult, ctx: GuardContext) -> tuple[ActionResult, Verdict]:
        """Return the action that may be executed and the verdict explaining any change."""
        ...


class FallbackAction(StrEnum):
    """What to do when inference fails."""

    RETRY = "retry"
    SWITCH_BACKEND = "switch_backend"
    USE_LAST_GOOD = "use_last_good"
    EMIT_EMPTY = "emit_empty"
    ABORT = "abort"


class FallbackPolicy(Protocol):
    """Decides how to react to an inference failure."""

    def on_error(self, error: InferenceError, obs: Observation) -> FallbackAction:
        """Choose a reaction for this failure."""
        ...


def require_action_shields(
    output_spec: Mapping[str, str], shields: Mapping[str, ActionShield]
) -> None:
    """Assembly-time safety guarantee: every ``action`` output must have a shield.

    Args:
        output_spec: Model output name → result kind.
        shields: Output name → shield configured for it.

    Raises:
        ConfigError: An action output has no shield, or a shield is bound to an output that is not
            an action.
    """
    for output, kind in output_spec.items():
        if kind == ActionResult.kind and output not in shields:
            raise ConfigError(
                f"action output {output!r} has no ActionShield; actions are never unshielded"
            )
    for output in shields:
        if output_spec.get(output) != ActionResult.kind:
            raise ConfigError(f"ActionShield bound to {output!r}, which is not an action output")


GUARDRAILS: Registry[type[Guardrail]] = Registry("guardrail")
ACTION_SHIELDS: Registry[type[ActionShield]] = Registry("action shield")
FALLBACK_POLICIES: Registry[type[FallbackPolicy]] = Registry("fallback policy")

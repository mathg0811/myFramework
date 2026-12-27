"""Guard chain: runs guardrails and action shields over a prediction (`docs/ARCHITECTURE.md` §5.7).

For each named output, applicable rules run in order; a refinement feeds the next rule; a
``REJECTED`` verdict stops the chain and removes the output. Action outputs must then pass their
shield — an action without a shield is rejected, never passed through (P2, DP-4). The chain itself
is stateless; history is supplied by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from visionarch.shared.core.errors import ContractViolation
from visionarch.shared.core.guard import (
    ActionShield,
    GuardContext,
    Guardrail,
    Verdict,
    VerdictLevel,
)
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.results import ActionResult, Prediction, Result

NO_SHIELD_RULE = "action_shield.missing"


class GuardChain:
    """Ordered guardrails plus action shields keyed by output name.

    Args:
        rules: Guardrails in the order they run.
        shields: Output name → action shield.
        metrics: Metrics sink; counts ``guard.verdicts`` by rule and level.
    """

    def __init__(
        self,
        rules: Sequence[Guardrail] = (),
        shields: Mapping[str, ActionShield] | None = None,
        *,
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        self._rules = tuple(rules)
        self._shields: Mapping[str, ActionShield] = MappingProxyType(dict(shields or {}))
        self._metrics = metrics

    @property
    def rules(self) -> tuple[Guardrail, ...]:
        """Guardrails in execution order."""
        return self._rules

    @property
    def shields(self) -> Mapping[str, ActionShield]:
        """Action shields keyed by output name."""
        return self._shields

    def apply(
        self, prediction: Prediction, ctx: GuardContext
    ) -> tuple[dict[str, Result], list[Verdict]]:
        """Judge every output.

        Returns:
            The accepted (possibly refined) outputs and every verdict, in order.
        """
        accepted: dict[str, Result] = {}
        verdicts: list[Verdict] = []
        for output, result in prediction.items():
            current: Result | None = result
            for rule in self._rules:
                if current is None or current.kind not in rule.applies_to:
                    continue
                verdict = rule.check(output, current, ctx)
                current = self._follow(verdict, output, current)
                verdicts.append(verdict)
            if isinstance(current, ActionResult):
                current = self._shield(output, current, ctx, verdicts)
            if current is not None:
                accepted[output] = current
        return accepted, verdicts

    def _follow(self, verdict: Verdict, output: str, current: Result) -> Result | None:
        if verdict.output != output:
            raise ContractViolation(
                f"rule {verdict.rule_id!r} judged output {verdict.output!r}, "
                f"but was given {output!r}"
            )
        self._metrics.count("guard.verdicts", rule=verdict.rule_id, level=str(verdict.level))
        if verdict.level is VerdictLevel.REJECTED:
            return None
        if verdict.refined is None:
            return current
        if verdict.refined.kind != current.kind:
            raise ContractViolation(
                f"rule {verdict.rule_id!r} refined a {current.kind!r} result "
                f"into {verdict.refined.kind!r}"
            )
        return verdict.refined

    def _shield(
        self, output: str, action: ActionResult, ctx: GuardContext, verdicts: list[Verdict]
    ) -> ActionResult | None:
        shield = self._shields.get(output)
        if shield is None:
            verdicts.append(
                Verdict(
                    level=VerdictLevel.REJECTED,
                    rule_id=NO_SHIELD_RULE,
                    output=output,
                    reasons=("action output has no shield; actions are never executed unshielded",),
                )
            )
            return None
        enforced, verdict = shield.enforce(action, ctx)
        verdicts.append(verdict)
        self._metrics.count("guard.verdicts", rule=verdict.rule_id, level=str(verdict.level))
        return None if verdict.level is VerdictLevel.REJECTED else enforced

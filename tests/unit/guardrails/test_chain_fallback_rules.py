from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.apps.testing import image_observation
from visionarch.modules.guardrails.chain import NO_SHIELD_RULE, GuardChain
from visionarch.modules.guardrails.fallback import DefaultFallbackPolicy
from visionarch.modules.guardrails.rules.basic import ConfidenceFloor
from visionarch.shared.core import (
    FALLBACK_POLICIES,
    GUARDRAILS,
    ActionResult,
    ActionSpace,
    BackendUnavailable,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    FallbackAction,
    GuardContext,
    InferenceError,
    InferenceTimeout,
    KeypointsResult,
    NumericalInstability,
    Result,
    TextResult,
    Timestamp,
    Verdict,
    VerdictLevel,
)

pytestmark = pytest.mark.unit

CTX = GuardContext(observation=image_observation(0), model_id="m")


def _det(scores: list[float]) -> DetectionsResult:
    n = len(scores)
    return DetectionsResult(
        stream="cam0",
        boxes=np.tile(np.array([[0, 0, 4, 4]], np.float32), (n, 1)),
        scores=np.array(scores, np.float32),
        class_ids=np.zeros(n, np.int32),
    )


def _action(value: float) -> ActionResult:
    return ActionResult(
        space="arm", values=np.full((1, 2), value, np.float32), t=Timestamp(0, "sim"), dt=0.1
    )


class _Rule:
    def __init__(
        self, rule_id: str, level: VerdictLevel, refine: Any = None, output: str | None = None
    ):
        self.rule_id = rule_id
        self.applies_to = frozenset({"detections"})
        self._level, self._refine, self._output = level, refine, output

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        reasons = () if self._level is VerdictLevel.PASS else ("because",)
        return Verdict(
            level=self._level,
            rule_id=self.rule_id,
            output=self._output or output,
            reasons=reasons,
            refined=self._refine,
        )


class _ClampShield:
    space = ActionSpace(
        name="arm",
        dim=2,
        low=np.array([-1.0, -1.0]),
        high=np.array([1.0, 1.0]),
        units=("rad", "rad"),
    )

    def enforce(self, action: ActionResult, ctx: GuardContext) -> tuple[ActionResult, Verdict]:
        if not np.all(np.isfinite(action.values)) or np.abs(action.values).max() > 10:
            return action, Verdict(
                level=VerdictLevel.REJECTED, rule_id="clamp", output="act", reasons=("far out",)
            )
        clipped = ActionResult(
            space=action.space,
            values=self.space.clip(action.values).astype(np.float32),
            t=action.t,
            dt=action.dt,
        )
        level = VerdictLevel.PASS if self.space.contains(action.values) else VerdictLevel.FLAGGED
        reasons = () if level is VerdictLevel.PASS else ("clamped",)
        return clipped, Verdict(level=level, rule_id="clamp", output="act", reasons=reasons)


class TestGuardChain:
    def test_refinements_feed_the_next_rule(self) -> None:
        metrics = InMemoryMetrics()
        chain = GuardChain([ConfidenceFloor(0.5), ConfidenceFloor(0.8)], metrics=metrics)
        accepted, verdicts = chain.apply({"det": _det([0.9, 0.6, 0.1])}, CTX)
        np.testing.assert_allclose(accepted["det"].scores, np.array([0.9]))  # type: ignore[attr-defined]
        assert [v.reasons for v in verdicts] == [
            ("removed 1 of 3 below 0.5",),
            ("removed 1 of 2 below 0.8",),
        ]
        assert len(metrics.values("guard.verdicts")) == 2

    def test_rejection_removes_output_and_stops_chain(self) -> None:
        chain = GuardChain([_Rule("r1", VerdictLevel.REJECTED), _Rule("r2", VerdictLevel.PASS)])
        accepted, verdicts = chain.apply({"det": _det([0.9])}, CTX)
        assert accepted == {}
        assert [v.rule_id for v in verdicts] == ["r1"]

    def test_rules_only_see_their_kinds(self) -> None:
        text = TextResult(text="hi", finish_reason="stop")
        accepted, verdicts = GuardChain([ConfidenceFloor()]).apply({"txt": text}, CTX)
        assert accepted == {"txt": text}
        assert verdicts == []

    def test_contract_breaches_by_rules_raise(self) -> None:
        with pytest.raises(ContractViolation, match="judged output"):
            GuardChain([_Rule("r", VerdictLevel.PASS, output="other")]).apply(
                {"det": _det([1])}, CTX
            )
        wrong = TextResult(text="x", finish_reason="stop")
        with pytest.raises(ContractViolation, match="refined"):
            GuardChain([_Rule("r", VerdictLevel.FLAGGED, refine=wrong)]).apply(
                {"det": _det([1])}, CTX
            )

    def test_actions_need_a_shield(self) -> None:
        accepted, verdicts = GuardChain().apply({"act": _action(0.0)}, CTX)
        assert accepted == {}
        assert verdicts[0].rule_id == NO_SHIELD_RULE
        assert verdicts[0].level is VerdictLevel.REJECTED

    def test_shield_clamps_or_rejects(self) -> None:
        chain = GuardChain(shields={"act": _ClampShield()})
        assert set(chain.shields) == {"act"}
        accepted, verdicts = chain.apply({"act": _action(5.0)}, CTX)
        act = accepted["act"]
        assert isinstance(act, ActionResult)
        np.testing.assert_allclose(act.values, np.ones((1, 2)))
        assert verdicts[0].level is VerdictLevel.FLAGGED
        accepted, verdicts = chain.apply({"act": _action(50.0)}, CTX)
        assert accepted == {}
        assert verdicts[0].level is VerdictLevel.REJECTED


class TestConfidenceFloor:
    def test_registered(self) -> None:
        assert GUARDRAILS.get("confidence_floor") is ConfidenceFloor

    def test_keypoints_and_pass_through(self) -> None:
        kp = KeypointsResult(
            stream="cam0",
            skeleton="coco17",
            boxes=np.zeros((2, 4), np.float32),
            box_scores=np.array([0.9, 0.1], np.float32),
            points=np.zeros((2, 17, 2), np.float32),
            point_scores=np.zeros((2, 17), np.float32),
            valid=np.zeros((2, 17), np.bool_),
        )
        verdict = ConfidenceFloor(0.5).check("pose", kp, CTX)
        assert verdict.refined is not None and len(verdict.refined) == 1  # type: ignore[arg-type]
        untouched = ConfidenceFloor(0.5).check("det", _det([0.9]), CTX)
        assert untouched.refined is None and untouched.level is VerdictLevel.PASS

    def test_validation(self) -> None:
        with pytest.raises(ConfigError):
            ConfidenceFloor(1.5)
        with pytest.raises(ContractViolation):
            ConfidenceFloor().check("t", TextResult(text="x", finish_reason="stop"), CTX)


class TestDefaultFallbackPolicy:
    def test_registered(self) -> None:
        assert FALLBACK_POLICIES.get("default") is DefaultFallbackPolicy

    def test_retry_then_exhausted(self) -> None:
        policy = DefaultFallbackPolicy(max_retries=2)
        obs = image_observation(7)
        actions = [policy.on_error(InferenceTimeout("slow"), obs) for _ in range(3)]
        assert actions == [FallbackAction.RETRY, FallbackAction.RETRY, FallbackAction.EMIT_EMPTY]
        assert policy.on_error(InferenceError("x"), image_observation(8)) is FallbackAction.RETRY

    def test_non_transient_errors(self) -> None:
        policy = DefaultFallbackPolicy(on_numerical=FallbackAction.SWITCH_BACKEND)
        obs = image_observation(1)
        assert policy.on_error(NumericalInstability("nan"), obs) is FallbackAction.SWITCH_BACKEND
        assert policy.on_error(BackendUnavailable("gone"), obs) is FallbackAction.ABORT

    def test_tracking_is_bounded(self) -> None:
        policy = DefaultFallbackPolicy(max_retries=0)
        for i in range(300):
            policy.on_error(InferenceError("x"), image_observation(i))
        assert len(policy._attempts) == 256

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_retries": -1},
            {"on_exhausted": FallbackAction.RETRY},
            {"on_numerical": FallbackAction.RETRY},
        ],
    )
    def test_invalid(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ConfigError):
            DefaultFallbackPolicy(**kwargs)

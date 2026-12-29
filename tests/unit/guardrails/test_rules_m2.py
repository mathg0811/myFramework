"""Failure-injection tests for the M2 baseline guardrails (docs/FAILURE_MODES.md)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from visionarch.apps.testing import image_observation
from visionarch.modules.guardrails.rules.basic import ClassAllowlist, CountCap, GeometrySanity
from visionarch.modules.guardrails.rules.pose import KeypointConfidence, MinPersonSize, PersonCap
from visionarch.shared.core import (
    GUARDRAILS,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    GuardContext,
    KeypointsResult,
    TextResult,
    VerdictLevel,
)

pytestmark = pytest.mark.unit

CTX = GuardContext(observation=image_observation(0, height=100, width=200), model_id="m")
TEXT = TextResult(text="x", finish_reason="stop")


def _det(
    boxes: list[list[int]] | list[list[float]],
    scores: list[float] | None = None,
    classes: list[int] | None = None,
) -> DetectionsResult:
    n = len(boxes)
    return DetectionsResult(
        stream="cam0",
        boxes=np.array(boxes, np.float32).reshape(-1, 4),
        scores=np.array(scores or [0.9] * n, np.float32),
        class_ids=np.array(classes or [0] * n, np.int32),
    )


def _kp(
    boxes: list[list[float]], box_scores: list[float], point_scores: float = 0.9
) -> KeypointsResult:
    n = len(boxes)
    return KeypointsResult(
        stream="cam0",
        skeleton="coco17",
        boxes=np.array(boxes, np.float32).reshape(-1, 4),
        box_scores=np.array(box_scores, np.float32),
        points=np.zeros((n, 17, 2), np.float32),
        point_scores=np.full((n, 17), point_scores, np.float32),
        valid=np.ones((n, 17), np.bool_),
    )


@pytest.mark.parametrize(
    "name",
    [
        "geometry_sanity",
        "class_allowlist",
        "count_cap",
        "person_cap",
        "min_person_size",
        "keypoint_confidence",
    ],
)
def test_registered(name: str) -> None:
    assert name in GUARDRAILS


class TestGeometrySanity:
    def test_clean_result_passes_untouched(self) -> None:
        verdict = GeometrySanity().check("det", _det([[10, 10, 50, 60]]), CTX)
        assert verdict.level is VerdictLevel.PASS and verdict.refined is None

    def test_removes_implausible_boxes(self) -> None:
        boxes = [
            [10, 10, 50, 60],  # fine
            [50, 50, 10, 10],  # inverted (FM-PE-01)
            [300, 10, 350, 50],  # outside the frame
            [10, 10, 11, 60],  # 1 px wide
            [0, 40, 190, 50],  # aspect 19
            [11, 11, 50, 60],  # near-duplicate of the first (FM-PE-03)
        ]
        verdict = GeometrySanity(duplicate_iou=0.9).check(
            "det", _det(boxes, [0.9, 0.9, 0.9, 0.9, 0.9, 0.5]), CTX
        )
        assert verdict.level is VerdictLevel.FLAGGED
        assert verdict.refined is not None and len(verdict.refined) == 1  # type: ignore[arg-type]
        text = " ".join(verdict.reasons)
        for part in (
            "1 inverted",
            "1 outside the frame",
            "smaller than",
            "aspect ratio",
            "1 near-duplicates",
        ):
            assert part in text

    def test_clipping_alone_passes(self) -> None:
        verdict = GeometrySanity().check("det", _det([[-10, -10, 50, 60]]), CTX)
        assert verdict.level is VerdictLevel.PASS and verdict.reasons == ("clipped 1 to the frame",)
        np.testing.assert_array_equal(verdict.refined.boxes, [[0, 0, 50, 60]])  # type: ignore[union-attr]
        unclipped = GeometrySanity(clip=False).check("det", _det([[-10, -10, 50, 60]]), CTX)
        assert unclipped.refined is None

    def test_duplicates_of_different_classes_survive_and_keypoints_work(self) -> None:
        det = _det([[10, 10, 50, 60], [10, 10, 50, 60]], classes=[0, 1])
        assert GeometrySanity().check("det", det, CTX).level is VerdictLevel.PASS
        kp = _kp([[10, 10, 50, 60], [-5, 10, 50, 60]], [0.9, 0.8])
        verdict = GeometrySanity().check("pose", kp, CTX)
        assert isinstance(verdict.refined, KeypointsResult) and len(verdict.refined) == 2

    @pytest.mark.parametrize(
        "kwargs", [{"min_size": 0}, {"max_aspect_ratio": 0.5}, {"duplicate_iou": 0}]
    )
    def test_invalid(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ConfigError):
            GeometrySanity(**kwargs)
        with pytest.raises(ContractViolation):
            GeometrySanity().check("t", TEXT, CTX)


class TestClassAllowlistAndCountCap:
    def test_allowlist(self) -> None:
        rule = ClassAllowlist([0, 32])
        verdict = rule.check("det", _det([[0, 0, 5, 5]] * 3, classes=[0, 1, 32]), CTX)
        assert verdict.level is VerdictLevel.PASS
        assert verdict.refined is not None and len(verdict.refined) == 2  # type: ignore[arg-type]
        assert rule.check("det", _det([[0, 0, 5, 5]]), CTX).refined is None
        with pytest.raises(ConfigError):
            ClassAllowlist([])
        with pytest.raises(ContractViolation):
            rule.check("t", TEXT, CTX)

    def test_count_cap_flags_hallucination_bursts(self) -> None:
        rule = CountCap(max_count=2)
        assert rule.check("det", _det([[0, 0, 5, 5]] * 2), CTX).level is VerdictLevel.PASS
        verdict = rule.check("det", _det([[0, 0, 5, 5]] * 3), CTX)
        assert verdict.level is VerdictLevel.FLAGGED and verdict.refined is None
        with pytest.raises(ConfigError):
            CountCap(0)


class TestPersonRules:
    def test_person_cap_keeps_top_k_persons_only(self) -> None:
        det = _det([[0, 0, 5, 5]] * 4, scores=[0.5, 0.9, 0.7, 0.99], classes=[0, 0, 0, 32])
        verdict = PersonCap(max_persons=2).check("det", det, CTX)
        assert verdict.level is VerdictLevel.FLAGGED
        refined = verdict.refined
        assert isinstance(refined, DetectionsResult)
        np.testing.assert_allclose(sorted(refined.scores.tolist()), [0.7, 0.9, 0.99], rtol=1e-6)
        kp = _kp([[0, 0, 5, 5]] * 3, [0.1, 0.8, 0.5])
        assert len(PersonCap(max_persons=1).check("pose", kp, CTX).refined) == 1  # type: ignore[arg-type]
        assert PersonCap(5).check("det", det, CTX).level is VerdictLevel.PASS
        with pytest.raises(ConfigError):
            PersonCap(0)
        with pytest.raises(ContractViolation):
            PersonCap().check("t", TEXT, CTX)

    def test_min_person_size_flags_but_keeps(self) -> None:
        det = _det([[0, 0, 10, 20], [0, 0, 10, 80], [0, 0, 10, 5]], classes=[0, 0, 32])
        verdict = MinPersonSize(min_height=48).check("det", det, CTX)
        assert verdict.level is VerdictLevel.FLAGGED and verdict.refined is None
        assert verdict.reasons == ("1 persons shorter than 48 px: low reliability",)
        assert (
            MinPersonSize(4).check("pose", _kp([[0, 0, 5, 50]], [0.9]), CTX).level
            is VerdictLevel.PASS
        )
        with pytest.raises(ConfigError):
            MinPersonSize(0)

    def test_keypoint_confidence_marks_unknown(self) -> None:
        kp = _kp([[0, 0, 5, 50]], [0.9], point_scores=0.2)
        verdict = KeypointConfidence(0.3).check("pose", kp, CTX)
        assert isinstance(verdict.refined, KeypointsResult)
        assert not verdict.refined.valid.any()
        assert verdict.refined.points is kp.points or np.array_equal(
            verdict.refined.points, kp.points
        )
        assert KeypointConfidence(0.1).check("pose", kp, CTX).refined is None
        with pytest.raises(ConfigError):
            KeypointConfidence(2)
        with pytest.raises(ContractViolation):
            KeypointConfidence().check("t", TEXT, CTX)

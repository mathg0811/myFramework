from __future__ import annotations

from typing import Any, ClassVar, Self

import numpy as np
import pytest

from visionarch.shared.core import (
    RESULT_KINDS,
    ActionSpace,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    KeypointsResult,
    Result,
    register_result_kind,
)

pytestmark = pytest.mark.unit


def _detections() -> DetectionsResult:
    return DetectionsResult(
        stream="cam0",
        boxes=np.array([[0, 0, 10, 10], [1, 1, 5, 5], [2, 2, 3, 3]], np.float32),
        scores=np.array([0.9, 0.2, 0.6], np.float32),
        class_ids=np.array([0, 0, 1], np.int32),
        labels={0: "person"},
    )


def test_detections_select_by_mask_and_indices() -> None:
    det = _detections()
    kept = det.select(det.scores >= 0.5)
    assert len(kept) == 2
    np.testing.assert_allclose(kept.scores, [0.9, 0.6])
    assert kept.labels == {0: "person"}
    assert len(det.select(np.array([2], np.intp))) == 1


def test_detections_coerce_dtypes() -> None:
    det = DetectionsResult(
        stream="cam0",
        boxes=[[0, 0, 1, 1]],  # type: ignore[arg-type]
        scores=[0.5],  # type: ignore[arg-type]
        class_ids=[2],  # type: ignore[arg-type]
    )
    assert det.boxes.dtype == np.float32
    assert det.class_ids.dtype == np.int32


def test_empty_detections() -> None:
    empty = DetectionsResult.empty("cam0", labels={1: "ball"})
    assert len(empty) == 0
    assert empty.labels == {1: "ball"}


def test_plausibility_is_not_a_contract() -> None:
    # An inverted box is a model failure for guardrails to flag, not an implementation bug.
    det = DetectionsResult(
        stream="cam0",
        boxes=np.array([[10, 10, 0, 0]], np.float32),
        scores=np.array([0.5], np.float32),
        class_ids=np.array([0], np.int32),
    )
    assert len(det) == 1


def test_keypoints_select_and_k() -> None:
    n, k = 3, 17
    kp = KeypointsResult(
        stream="cam0",
        skeleton="coco17",
        boxes=np.zeros((n, 4), np.float32),
        box_scores=np.array([0.9, 0.1, 0.5], np.float32),
        points=np.zeros((n, k, 2), np.float32),
        point_scores=np.zeros((n, k), np.float32),
        valid=np.zeros((n, k), np.bool_),
    )
    assert kp.num_keypoints == 17
    assert len(kp.select(kp.box_scores > 0.3)) == 2


class TestActionSpace:
    def _space(self, **overrides: Any) -> ActionSpace:
        fields: dict[str, Any] = {
            "name": "joint_position",
            "dim": 2,
            "low": [-1.0, 0.0],
            "high": [1.0, 2.0],
            "units": ("rad", "rad"),
            "max_rate": [0.5, 0.5],
        }
        fields.update(overrides)
        return ActionSpace(**fields)

    def test_contains_and_clip(self) -> None:
        space = self._space()
        inside = np.array([[0.0, 1.0], [1.0, 2.0]])
        outside = np.array([[2.0, -1.0]])
        assert space.contains(inside)
        assert not space.contains(outside)
        np.testing.assert_allclose(space.clip(outside), [[1.0, 0.0]])
        assert space.max_rate is not None and not space.max_rate.flags.writeable

    @pytest.mark.parametrize(
        "overrides",
        [
            {"name": ""},
            {"dim": 0},
            {"low": [0.0]},
            {"low": [2.0, 0.0]},
            {"high": [np.inf, 1.0]},
            {"units": ("rad",)},
            {"max_rate": [0.5]},
            {"max_rate": [0.0, 1.0]},
        ],
    )
    def test_invalid(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ContractViolation):
            self._space(**overrides)

    def test_without_rate_limits(self) -> None:
        assert self._space(max_rate=None).max_rate is None


def test_projects_can_register_their_own_kind() -> None:
    class AttackPhaseResult(Result):
        kind: ClassVar[str] = "test-attack-phase"

        def __init__(self, phase: str) -> None:
            self.phase = phase

        def to_dict(self) -> dict[str, Any]:
            return {**self._header(), "phase": self.phase}

        @classmethod
        def from_dict(cls, data: Any) -> Self:
            cls._check_header(data)
            return cls(data["phase"])

    register_result_kind(AttackPhaseResult)
    try:
        assert RESULT_KINDS.get("test-attack-phase") is AttackPhaseResult
        with pytest.raises(ConfigError):
            register_result_kind(AttackPhaseResult)
    finally:
        RESULT_KINDS._items.pop("test-attack-phase")

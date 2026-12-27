"""Shared contract suite for every registered result kind (`docs/ARCHITECTURE.md` §6).

Every kind in ``RESULT_KINDS`` must have an entry in ``CASES``: valid examples that construct and
survive a ``to_dict`` -> ``from_dict`` round trip, and invalid factories that must raise
``ContractViolation``. A project that registers a new kind adds its cases here (or reuses
``assert_result_contract``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pytest

from visionarch.shared.core import (
    RESULT_KINDS,
    ActionResult,
    ContractViolation,
    DetectionsResult,
    Event,
    EventsResult,
    KeypointsResult,
    RegressionResult,
    Result,
    TextResult,
    Timestamp,
    TracksResult,
    result_from_dict,
)

pytestmark = pytest.mark.contract

K = 17


def _detections(**overrides: object) -> DetectionsResult:
    fields: dict[str, object] = {
        "stream": "cam0",
        "boxes": np.array([[1, 2, 30, 40], [5, 5, 10, 10]], np.float32),
        "scores": np.array([0.9, 0.1], np.float32),
        "class_ids": np.array([0, 3], np.int32),
        "labels": {0: "person", 3: "ball"},
    }
    fields.update(overrides)
    return DetectionsResult(**fields)  # type: ignore[arg-type]


def _keypoints(n: int = 2, **overrides: object) -> KeypointsResult:
    fields: dict[str, object] = {
        "stream": "cam0",
        "skeleton": "coco17",
        "boxes": np.tile(np.array([[0, 0, 50, 100]], np.float32), (n, 1)),
        "box_scores": np.full(n, 0.8, np.float32),
        "points": np.random.default_rng(0).random((n, K, 2)).astype(np.float32) * 50,
        "point_scores": np.full((n, K), 0.5, np.float32),
        "valid": np.ones((n, K), np.bool_),
    }
    fields.update(overrides)
    return KeypointsResult(**fields)  # type: ignore[arg-type]


def _regression(**overrides: object) -> RegressionResult:
    fields: dict[str, object] = {
        "values": {"ball_speed": np.array(27.5), "heights": np.array([1.0, 2.0])},
        "units": {"ball_speed": "m/s", "heights": "m"},
    }
    fields.update(overrides)
    return RegressionResult(**fields)  # type: ignore[arg-type]


def _text(**overrides: object) -> TextResult:
    fields: dict[str, object] = {
        "text": "spike",
        "finish_reason": "stop",
        "structured": {"phase": "contact"},
    }
    fields.update(overrides)
    return TextResult(**fields)  # type: ignore[arg-type]


def _action(**overrides: object) -> ActionResult:
    fields: dict[str, object] = {
        "space": "joint_position",
        "values": np.zeros((4, 7), np.float32),
        "t": Timestamp(1_000, "sim"),
        "dt": 0.05,
    }
    fields.update(overrides)
    return ActionResult(**fields)  # type: ignore[arg-type]


def _tracks(**overrides: object) -> TracksResult:
    fields: dict[str, object] = {
        "source_output": "pose",
        "track_ids": np.array([0, 4, -1], np.int64),
        "hits": np.array([3, 1, 0], np.int64),
        "confirmed": np.array([True, False, False]),
    }
    fields.update(overrides)
    return TracksResult(**fields)  # type: ignore[arg-type]


def _event(**overrides: object) -> Event:
    fields: dict[str, object] = {
        "event_type": "jump",
        "track_id": 4,
        "t_start": Timestamp(1_000_000_000, "cam0"),
        "t_end": Timestamp(1_500_000_000, "cam0"),
        "values": {"height": 0.52, "flight_time": 0.5},
        "units": {"height": "m", "flight_time": "s"},
        "uncertainty": {"height": 0.04},
    }
    fields.update(overrides)
    return Event(**fields)  # type: ignore[arg-type]


@dataclass(frozen=True)
class KindCase:
    valid: Sequence[Callable[[], Result]]
    invalid: Sequence[Callable[[], Result]]


CASES: dict[str, KindCase] = {
    "detections": KindCase(
        valid=[
            _detections,
            lambda: DetectionsResult.empty("cam0"),
            lambda: _detections(boxes=[[0.0, 0.0, 1.0, 1.0]], scores=[1.0], class_ids=[1]),
        ],
        invalid=[
            lambda: _detections(stream=""),
            lambda: _detections(boxes=np.zeros((2, 3), np.float32)),
            lambda: _detections(scores=np.array([0.5], np.float32)),
            lambda: _detections(class_ids=np.array([0], np.int32)),
            lambda: _detections(scores=np.array([1.5, 0.1], np.float32)),
            lambda: _detections(boxes=np.array([[np.nan, 0, 1, 1], [0, 0, 1, 1]], np.float32)),
            lambda: _detections(boxes="not an array"),
        ],
    ),
    "keypoints": KindCase(
        valid=[_keypoints, lambda: _keypoints(n=0)],
        invalid=[
            lambda: _keypoints(stream=""),
            lambda: _keypoints(skeleton="unknown-skeleton"),
            lambda: _keypoints(points=np.zeros((2, 5, 2), np.float32)),
            lambda: _keypoints(point_scores=np.full((2, K), 2.0, np.float32)),
            lambda: _keypoints(valid=np.ones((1, K), np.bool_)),
            lambda: _keypoints(points=np.full((2, K, 2), np.nan, np.float32)),
            lambda: _keypoints(box_scores=np.array([0.5], np.float32)),
        ],
    ),
    "regression": KindCase(
        valid=[_regression],
        invalid=[
            lambda: _regression(values={}, units={}),
            lambda: _regression(units={"ball_speed": "m/s"}),
            lambda: _regression(
                values={"ball_speed": np.array(np.inf), "heights": np.array([1.0])}
            ),
            lambda: _regression(values={"ball_speed": "fast", "heights": np.array([1.0])}),
        ],
    ),
    "text": KindCase(
        valid=[_text, lambda: _text(structured=None, finish_reason="length")],
        invalid=[lambda: _text(finish_reason="crashed")],
    ),
    "action": KindCase(
        valid=[_action, lambda: _action(values=np.ones((1, 1), np.float32))],
        invalid=[
            lambda: _action(space=""),
            lambda: _action(values=np.zeros((0, 7), np.float32)),
            lambda: _action(values=np.zeros((4, 0), np.float32)),
            lambda: _action(values=np.zeros(7, np.float32)),
            lambda: _action(values=np.full((2, 2), np.nan, np.float32)),
            lambda: _action(dt=0.0),
        ],
    ),
    "tracks": KindCase(
        valid=[
            _tracks,
            lambda: _tracks(track_ids=[], hits=[], confirmed=[]),
        ],
        invalid=[
            lambda: _tracks(source_output=""),
            lambda: _tracks(track_ids=np.array([0, 0, 1], np.int64)),
            lambda: _tracks(track_ids=np.array([0, 1, -2], np.int64)),
            lambda: _tracks(hits=np.array([1, 1], np.int64)),
            lambda: _tracks(hits=np.array([1, -1, 0], np.int64)),
            lambda: _tracks(confirmed=np.array([True, False, True])),
            lambda: _tracks(track_ids=np.zeros((3, 1), np.int64)),
        ],
    ),
    "events": KindCase(
        valid=[
            lambda: EventsResult(
                events=(_event(), _event(track_id=-1, values={}, units={}, uncertainty={}))
            ),
            EventsResult,
        ],
        invalid=[
            lambda: EventsResult(events=("jump",)),  # type: ignore[arg-type]
            lambda: EventsResult(events=(_event(event_type=""),)),
            lambda: EventsResult(events=(_event(track_id=-2),)),
            lambda: EventsResult(events=(_event(t_end=Timestamp(0, "cam0")),)),
            lambda: EventsResult(events=(_event(t_end=Timestamp(2_000_000_000, "sim")),)),
            lambda: EventsResult(events=(_event(units={"height": "m"}),)),
            lambda: EventsResult(events=(_event(uncertainty={"speed": 1.0}),)),
            lambda: EventsResult(events=(_event(uncertainty={"height": -0.1}),)),
            lambda: EventsResult(
                events=(_event(values={"height": float("nan"), "flight_time": 0.5}),)
            ),
        ],
    ),
}


def assert_result_contract(case: KindCase) -> None:
    """The reusable contract: valid instances round-trip, invalid ones raise ContractViolation."""
    for make in case.valid:
        result = make()
        data = result.to_dict()
        assert data["kind"] == result.kind
        restored = result_from_dict(json.loads(json.dumps(data)))
        assert type(restored) is type(result)
        assert restored.to_dict() == data
    for make in case.invalid:
        with pytest.raises(ContractViolation):
            make()


def test_every_registered_kind_has_contract_cases() -> None:
    missing = set(RESULT_KINDS.names()) - set(CASES)
    assert not missing, f"result kinds without contract tests: {sorted(missing)}"


@pytest.mark.parametrize("kind", sorted(CASES))
def test_result_kind_contract(kind: str) -> None:
    assert RESULT_KINDS.get(kind).kind == kind
    assert_result_contract(CASES[kind])


@pytest.mark.parametrize("kind", sorted(CASES))
def test_result_arrays_are_read_only(kind: str) -> None:
    result = CASES[kind].valid[0]()
    arrays = [v for v in vars(result).values() if isinstance(v, np.ndarray)]
    if isinstance(result, RegressionResult):
        arrays = list(result.values.values())
    for array in arrays:
        assert not array.flags.writeable


def test_from_dict_rejects_wrong_kind_and_version() -> None:
    data = _detections().to_dict()
    with pytest.raises(ContractViolation):
        KeypointsResult.from_dict(data)
    with pytest.raises(ContractViolation):
        DetectionsResult.from_dict({**data, "schema_version": 99})


def test_result_from_dict_rejects_unknown_or_missing_kind() -> None:
    with pytest.raises(ContractViolation):
        result_from_dict({"kind": "no-such-kind"})
    with pytest.raises(ContractViolation):
        result_from_dict({})


def test_action_horizon() -> None:
    assert _action().horizon == 4


def test_event_duration_and_events_length() -> None:
    event = _event()
    assert event.duration_s == pytest.approx(0.5)
    assert len(EventsResult(events=(event, event))) == 2
    assert len(_tracks()) == 3

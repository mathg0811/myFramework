from __future__ import annotations

import numpy as np
import pytest

from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.apps.testing import image_observation
from visionarch.modules.analysis.tracking import IoUTracker
from visionarch.shared.core import (
    AnalysisInput,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    Result,
    TextResult,
    TracksResult,
)

pytestmark = pytest.mark.unit


def _frame(
    t_s: float, boxes: list[list[float]], class_ids: list[int] | None = None
) -> AnalysisInput:
    det = DetectionsResult(
        stream="cam0",
        boxes=np.asarray(boxes, np.float32).reshape(-1, 4),
        scores=np.full(len(boxes), 0.9, np.float32),
        class_ids=np.asarray(class_ids or [0] * len(boxes), np.int32),
    )
    obs = image_observation(round(t_s * 1000), fps=1000.0)  # t = t_s
    return AnalysisInput(observation=obs, predictions={"det": det})


def _tracks(tracker: IoUTracker, frame: AnalysisInput) -> TracksResult:
    result = tracker.update(frame)["tracks"]
    assert isinstance(result, TracksResult)
    return result


def _tracker(**kwargs: object) -> IoUTracker:
    return IoUTracker(input="det", input_kind="detections", **kwargs)  # type: ignore[arg-type]


def test_ids_are_stable_and_confirmed_after_min_hits() -> None:
    tracker = _tracker(min_hits=2)
    first = _tracks(tracker, _frame(0.0, [[0, 0, 10, 20], [100, 0, 110, 20]]))
    assert first.track_ids.tolist() == [0, 1]
    assert not first.confirmed.any()
    # Same people, listed in the other order and moved slightly.
    second = _tracks(tracker, _frame(0.1, [[101, 1, 111, 21], [1, 1, 11, 21]]))
    assert second.track_ids.tolist() == [1, 0]
    assert second.hits.tolist() == [2, 2]
    assert second.confirmed.all()
    assert second.source_output == "det"


def test_constant_velocity_keeps_a_fast_box_matched() -> None:
    # A 20 px box starts slowly, then moves 18 px per frame: consecutive boxes overlap with IoU
    # 0.05, far below the threshold; the predicted boxes still match.
    tracker = _tracker(iou_threshold=0.3, velocity_smoothing=1.0)
    xs = [0, 8, 26, 44, 62, 80]
    ids = [
        int(_tracks(tracker, _frame(i * 0.1, [[x, 0, x + 20, 40]])).track_ids[0])
        for i, x in enumerate(xs)
    ]
    assert ids == [0] * len(xs)


def test_a_lost_track_expires_and_a_new_id_starts() -> None:
    metrics = InMemoryMetrics()
    tracker = _tracker(max_age_s=0.2, metrics=metrics)
    _tracks(tracker, _frame(0.0, [[0, 0, 10, 10]]))
    _tracks(tracker, _frame(0.1, []))
    assert _tracks(tracker, _frame(0.15, [[0, 0, 10, 10]])).track_ids.tolist() == [0]
    _tracks(tracker, _frame(0.5, []))
    assert _tracks(tracker, _frame(0.6, [[0, 0, 10, 10]])).track_ids.tolist() == [1]
    assert sum(metrics.values("analysis.tracks.lost")) == 1


def test_class_filter_leaves_other_classes_untracked() -> None:
    tracker = _tracker(class_id=0)
    tracks = _tracks(tracker, _frame(0.0, [[0, 0, 10, 10], [50, 50, 60, 60]], class_ids=[0, 32]))
    assert tracks.track_ids.tolist() == [0, -1]
    assert tracks.hits.tolist() == [1, 0]


def test_one_box_takes_one_track() -> None:
    tracker = _tracker()
    _tracks(tracker, _frame(0.0, [[0, 0, 10, 10], [2, 0, 12, 10]]))
    tracks = _tracks(tracker, _frame(0.1, [[1, 0, 11, 10]]))
    assert len(tracks) == 1 and tracks.track_ids[0] in (0, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_kind": "text"},
        {"iou_threshold": 1.0},
        {"min_hits": 0},
        {"max_age_s": 0.0},
        {"velocity_smoothing": 0.0},
        {"input_kind": "keypoints", "class_id": 0},
    ],
)
def test_invalid_options_fail_at_construction(kwargs: dict[str, object]) -> None:
    options: dict[str, object] = {"input": "det", "input_kind": "detections", **kwargs}
    with pytest.raises(ConfigError):
        IoUTracker(**options)  # type: ignore[arg-type]


def test_an_input_without_boxes_is_a_contract_violation() -> None:
    tracker = _tracker()
    frame = _frame(0.0, [])
    text: Result = TextResult(text="x", finish_reason="stop")
    with pytest.raises(ContractViolation):
        tracker.update(AnalysisInput(observation=frame.observation, predictions={"det": text}))


def test_declared_inputs_and_outputs() -> None:
    tracker = IoUTracker()
    assert dict(tracker.inputs) == {"pose": "keypoints"}
    assert dict(tracker.outputs) == {"tracks": "tracks"}


def test_weak_boxes_continue_tracks_but_never_start_them() -> None:
    tracker = _tracker(new_track_score=0.6)

    def frame(t: float, boxes: list[list[float]], scores: list[float]) -> AnalysisInput:
        item = _frame(t, boxes)
        det = item.predictions["det"]
        assert isinstance(det, DetectionsResult)
        weak = DetectionsResult(
            stream="cam0",
            boxes=det.boxes,
            scores=np.asarray(scores, np.float32),
            class_ids=det.class_ids,
        )
        return AnalysisInput(observation=item.observation, predictions={"det": weak})

    first = _tracks(tracker, frame(0.0, [[0, 0, 10, 20], [50, 0, 60, 20]], [0.9, 0.4]))
    assert first.track_ids.tolist() == [0, -1]
    # The confident track continues even when its box turns weak.
    second = _tracks(tracker, frame(0.1, [[1, 0, 11, 20], [50, 0, 60, 20]], [0.4, 0.4]))
    assert second.track_ids.tolist() == [0, -1]
    with pytest.raises(ConfigError):
        _tracker(new_track_score=1.5)

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from visionarch.adapters.io.sinks.jsonl import JsonLinesSink, read_records
from visionarch.apps.cli import EXIT_CONFIG, EXIT_OK, main
from visionarch.modules.evaluation.compare import compare_runs, render_comparison
from visionarch.modules.evaluation.keypoints import (
    PoseSample,
    PoseTruth,
    average_precision,
    greedy_match,
    oks_matrix,
    pck,
    sigmas_for,
)
from visionarch.shared.core import (
    ConfigError,
    ContractViolation,
    DetectionsResult,
    KeypointsResult,
    ResultRecord,
    Timestamp,
    Verdict,
    VerdictLevel,
)
from visionarch.shared.core.skeletons import COCO17, Skeleton

pytestmark = pytest.mark.unit

K = 17
SIGMAS = sigmas_for("coco17")


def _person(x0: float, y0: float, *, score: float = 0.9, shift: float = 0.0) -> dict[str, Any]:
    """A 40 x 100 person box with keypoints spread inside it."""
    rng = np.random.default_rng(int(x0 * 7 + y0))
    points = np.stack([x0 + rng.uniform(0, 40, K), y0 + rng.uniform(0, 100, K)], axis=-1)
    return {
        "box": [x0, y0, x0 + 40, y0 + 100],
        "score": score,
        "points": points + shift,
    }


def _keypoints(people: list[dict[str, Any]], valid: np.ndarray | None = None) -> KeypointsResult:
    n = len(people)
    return KeypointsResult(
        stream="cam0",
        skeleton="coco17",
        boxes=np.array([p["box"] for p in people], np.float32).reshape(n, 4),
        box_scores=np.array([p["score"] for p in people], np.float32),
        points=np.array([p["points"] for p in people], np.float32).reshape(n, K, 2),
        point_scores=np.full((n, K), 0.9, np.float32),
        valid=np.ones((n, K), bool) if valid is None else valid,
    )


def _sample(truth: list[dict[str, Any]], predicted: list[dict[str, Any]]) -> PoseSample:
    pred = _keypoints(predicted)
    return PoseSample(pred.points, pred.box_scores, PoseTruth.from_keypoints(_keypoints(truth)))


class TestOks:
    def test_identical_points_score_one_and_offsets_follow_the_formula(self) -> None:
        truth = PoseTruth.from_keypoints(_keypoints([_person(0, 0)]))
        assert oks_matrix(truth.points, truth, SIGMAS)[0, 0] == pytest.approx(1.0)
        shifted = truth.points + np.array([3.0, 4.0])  # 5 px away everywhere
        area = 40 * 100
        expected = np.mean(np.exp(-25.0 / (2 * area * (2 * SIGMAS) ** 2)))
        assert oks_matrix(shifted, truth, SIGMAS)[0, 0] == pytest.approx(expected)

    def test_only_visible_keypoints_count(self) -> None:
        valid = np.zeros((1, K), bool)
        valid[0, :5] = True
        person = _person(0, 0)
        truth = PoseTruth.from_keypoints(_keypoints([person], valid))
        far = truth.points.copy()
        far[0, 5:] += 1000.0  # invisible keypoints are ignored
        assert oks_matrix(far, truth, SIGMAS)[0, 0] == pytest.approx(1.0)

    def test_truth_without_visible_keypoints_is_dropped(self) -> None:
        result = _keypoints([_person(0, 0), _person(100, 0)], np.zeros((2, K), bool))
        assert len(PoseTruth.from_keypoints(result)) == 0
        assert oks_matrix(np.zeros((1, K, 2)), PoseTruth.from_keypoints(result), SIGMAS).shape == (
            1,
            0,
        )

    def test_sigmas_required(self) -> None:
        from visionarch.shared.core.skeletons import SKELETONS

        SKELETONS.add("test-nosigma", Skeleton("test-nosigma", ("a", "b"), ((0, 1),), ()))
        try:
            with pytest.raises(ContractViolation, match="no OKS sigmas"):
                sigmas_for("test-nosigma")
        finally:
            SKELETONS._items.pop("test-nosigma")
        assert len(COCO17.oks_sigmas) == K
        with pytest.raises(ContractViolation, match="oks_sigmas"):
            Skeleton("bad", ("a", "b"), (), (), oks_sigmas=(0.1,))


class TestMatchingAndAp:
    def test_greedy_match_by_score(self) -> None:
        similarity = np.array([[0.9, 0.6], [0.95, 0.2]])
        # prediction 1 has the higher score and takes truth 0; prediction 0 falls back to truth 1
        assert greedy_match(np.array([0.5, 0.8]), similarity, 0.5) == [(1, 0), (0, 1)]
        assert greedy_match(np.array([0.5, 0.8]), similarity, 0.7) == [(1, 0)]
        assert greedy_match(np.array([]), np.zeros((0, 2)), 0.5) == []

    def test_perfect_predictions(self) -> None:
        people = [_person(0, 0), _person(100, 0)]
        result = average_precision([_sample(people, people)], SIGMAS)
        assert result["ap"] == pytest.approx(1.0) and result["ap50"] == 1.0
        assert result["num_truth"] == 2

    def test_false_positive_ranked_first_halves_precision(self) -> None:
        truth = [_person(0, 0)]
        ghost = _person(300, 300, score=0.95)
        assert average_precision([_sample(truth, [ghost, _person(0, 0, score=0.8)])], SIGMAS)[
            "ap"
        ] == pytest.approx(0.5)
        low_ghost = {**ghost, "score": 0.1}
        assert average_precision([_sample(truth, [_person(0, 0), low_ghost])], SIGMAS)[
            "ap"
        ] == pytest.approx(1.0)

    def test_empty_cases(self) -> None:
        assert math.isnan(average_precision([_sample([], [_person(0, 0)])], SIGMAS)["ap"])
        assert average_precision([_sample([_person(0, 0)], [])], SIGMAS)["ap"] == 0.0

    def test_pck(self) -> None:
        truth = [_person(0, 0), _person(200, 0)]
        close = _person(0, 0, shift=5.0)  # 7.1 px off; limit 0.1 x 100 = 10 px
        assert pck([_sample(truth, [close])], SIGMAS, alpha=0.1) == pytest.approx(0.5)
        assert pck([_sample(truth, [close])], SIGMAS, alpha=0.05) == 0.0
        assert math.isnan(pck([_sample([], [])], SIGMAS))
        with pytest.raises(ContractViolation):
            pck([], SIGMAS, alpha=0)


def _record(obs_id: int, **predictions: Any) -> ResultRecord:
    return ResultRecord(
        obs_id=obs_id,
        source_id="clip",
        t=Timestamp(obs_id * 40_000_000, "clip"),
        model_id="m",
        predictions=predictions,
        verdicts=(Verdict(level=VerdictLevel.FLAGGED, rule_id="r", output="pose", reasons=("x",)),),
    )


def _detections(boxes: list[list[float]], scores: list[float], classes: list[int]) -> Any:
    return DetectionsResult(
        stream="cam0",
        boxes=np.array(boxes, np.float32).reshape(-1, 4),
        scores=np.array(scores, np.float32),
        class_ids=np.array(classes, np.int32),
    )


class TestCompareRuns:
    def test_a_run_agrees_with_itself(self) -> None:
        people = [_person(0, 0), _person(100, 0)]
        dets = _detections([[0, 0, 40, 100], [100, 0, 140, 100]], [0.9, 0.8], [0, 0])
        run = [_record(i, pose=_keypoints(people), detections=dets) for i in range(3)]
        report = compare_runs(run, run)
        pose, det = report["outputs"]["pose"], report["outputs"]["detections"]
        assert pose["ap"] == pytest.approx(1.0) and pose["mean_oks"] == pytest.approx(1.0)
        assert pose["mean_displacement_px"] == pytest.approx(0.0)
        assert det["recall"] == 1.0 and det["mean_iou"] == pytest.approx(1.0)
        assert det["max_abs_score_delta"] == 0.0
        assert report["observations"] == {"compared": 3, "only_reference": 0, "only_candidate": 0}

    def test_differences_are_measured(self) -> None:
        reference = [
            _record(
                0,
                pose=_keypoints([_person(0, 0)]),
                detections=_detections([[0, 0, 40, 100]], [0.9], [0]),
            ),
            _record(1, pose=_keypoints([_person(0, 0)])),
        ]
        candidate = [
            _record(
                0,
                pose=_keypoints([_person(0, 0, shift=2.0)]),
                detections=_detections([[0, 0, 40, 100], [0, 0, 40, 100]], [0.85, 0.5], [0, 32]),
            ),
            _record(1, pose=_detections([], [], [])),  # wrong kind
            _record(2),
        ]
        report = compare_runs(reference, candidate)
        pose = report["outputs"]["pose"]
        assert pose["kind_mismatch"] == 1
        assert pose["mean_displacement_px"] == pytest.approx(np.hypot(2, 2), rel=1e-4)
        assert 0 < pose["mean_oks"] < 1
        det = report["outputs"]["detections"]
        assert det["recall"] == 1.0 and det["precision"] == 0.5  # class 32 is unmatched
        assert det["max_abs_score_delta"] == pytest.approx(0.05, abs=1e-6)
        assert report["observations"]["only_candidate"] == 1
        text = render_comparison(report, reference="a.jsonl", candidate="b.jsonl")
        assert "## `pose` (keypoints)" in text and "| kind_mismatch | 1 |" in text

    def test_missing_outputs_and_unsupported_kinds(self) -> None:
        from visionarch.shared.core.results import TextResult

        text = TextResult(text="hi", finish_reason="stop")
        report = compare_runs([_record(0, caption=text)], [_record(0)])
        caption = report["outputs"]["caption"]
        assert caption["missing_in_candidate"] == 1 and "no comparison" in caption["note"]
        assert "| note |" in render_comparison(report, reference="a", candidate="b")

    def test_skeleton_mismatch_and_no_overlap(self) -> None:
        with pytest.raises(ConfigError, match="share no observation"):
            compare_runs([_record(0)], [_record(1)])
        assert compare_runs([_record(0)], [_record(0)])["outputs"] == {}
        pose = _keypoints([_person(0, 0)])
        missing = compare_runs([_record(0, pose=pose)], [_record(0)])["outputs"]["pose"]
        assert missing["missing_in_candidate"] == 1 and "ap" not in missing
        from dataclasses import replace

        from visionarch.shared.core.skeletons import SKELETONS

        SKELETONS.add("test-coco-copy", replace(COCO17, name="test-coco-copy"))
        try:
            other = replace(pose, skeleton="test-coco-copy")
            differs = compare_runs([_record(0, pose=pose)], [_record(0, pose=other)])
            assert "skeletons differ" in differs["outputs"]["pose"]["note"]
        finally:
            SKELETONS._items.pop("test-coco-copy")


class TestRecordsRoundTrip:
    def test_jsonl_round_trip(self, tmp_path: Path) -> None:
        sink = JsonLinesSink(str(tmp_path / "out.jsonl"))
        record = _record(4, pose=_keypoints([_person(0, 0)]))
        sink.write(record)
        sink.close()
        [again] = list(read_records(tmp_path / "out.jsonl"))
        assert again.to_dict() == record.to_dict()
        assert again.verdicts[0].level is VerdictLevel.FLAGGED

    def test_read_errors(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="cannot read"):
            list(read_records(tmp_path / "missing.jsonl"))
        bad = tmp_path / "bad.jsonl"
        bad.write_text('\n{"obs_id": 1}\n', encoding="utf-8")
        with pytest.raises(ConfigError, match=r"bad.jsonl:2: not a result record"):
            list(read_records(bad))
        with pytest.raises(ContractViolation, match="invalid serialized verdict"):
            Verdict.from_dict({"level": "nope", "rule_id": "r", "output": "o"})


class TestCli:
    def _cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        return main(list(args), out=out, err=err), out.getvalue(), err.getvalue()

    def test_eval_compare(self, tmp_path: Path) -> None:
        path = tmp_path / "run.jsonl"
        sink = JsonLinesSink(str(path))
        for i in range(2):
            sink.write(_record(i, pose=_keypoints([_person(0, 0)])))
        sink.close()
        code, out, _ = self._cli("eval", "compare", str(path), str(path))
        assert code == EXIT_OK and "# Run comparison" in out
        target = tmp_path / "cmp.json"
        code, out, _ = self._cli(
            "eval", "compare", str(path), str(path), "--json", "--out", str(target)
        )
        assert code == EXIT_OK and json.loads(out)["outputs"]["pose"]["ap"] == pytest.approx(1.0)
        assert json.loads(target.read_text(encoding="utf-8"))["kind"] == "visionarch.comparison"
        code, _, err = self._cli("eval", "compare", str(path), str(tmp_path / "none.jsonl"))
        assert code == EXIT_CONFIG and "cannot read" in err

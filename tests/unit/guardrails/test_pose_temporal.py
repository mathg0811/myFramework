"""Failure-injection tests for the temporal pose guardrails (one per catalogued failure mode)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from visionarch.apps.testing import (
    ListSource,
    MemorySink,
    ScriptedModel,
    image_observation,
    mirror_left_right,
    pose_result,
    pose_track,
    spike_keypoint,
    stretch_bone,
)
from visionarch.modules.guardrails.chain import GuardChain
from visionarch.modules.guardrails.fallback import DefaultFallbackPolicy
from visionarch.modules.guardrails.rules.pose_temporal import (
    BoneLengthConsistency,
    LeftRightSwap,
    TemporalSmoothness,
    associate,
    previous_keypoints,
)
from visionarch.modules.pipeline.runner import Runner
from visionarch.shared.core import (
    GUARDRAILS,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    GuardContext,
    HistoryEntry,
    KeypointsResult,
    Timestamp,
    VerdictLevel,
)

pytestmark = pytest.mark.unit

FPS = 25.0
L_WRIST, L_ELBOW, L_KNEE, L_ANKLE = 9, 7, 13, 15


def _ctx(previous: KeypointsResult | None, *, frame: int = 1, gap: int = 1) -> GuardContext:
    obs = image_observation(frame, fps=FPS)
    history: tuple[HistoryEntry, ...] = ()
    if previous is not None:
        t = Timestamp(round((frame - gap) * 1e9 / FPS), obs.t.clock)
        history = (HistoryEntry(obs_id=frame - gap, t=t, prediction={"pose": previous}),)
    return GuardContext(observation=obs, model_id="m", history=history)


def _check(rule: Any, previous: KeypointsResult | None, current: KeypointsResult) -> Any:
    return rule.check("pose", current, _ctx(previous))


RULES: list[Any] = [TemporalSmoothness(), BoneLengthConsistency(), LeftRightSwap()]


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.rule_id)
def test_clean_motion_raises_no_alarm(rule: Any) -> None:
    track = pose_track(25, fps=FPS, speed=4.0)  # brisk movement, arm swing
    for before, after in itertools.pairwise(track):
        assert _check(rule, before, after).level is VerdictLevel.PASS


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.rule_id)
def test_no_history_no_judgement(rule: Any) -> None:
    current = pose_result([(0, 0, 200)])
    assert _check(rule, None, current).level is VerdictLevel.PASS
    stale = rule.check("pose", current, _ctx(current, frame=20, gap=20))  # 0.8 s old: ignored
    assert stale.level is VerdictLevel.PASS


class TestTemporalSmoothness:
    def test_fm_pe_07_keypoint_spike_is_flagged(self) -> None:
        before, after = pose_track(2, fps=FPS)
        spiked = spike_keypoint(after, 0, L_WRIST, dx=150, dy=0)  # 0.75 heights in 40 ms
        verdict = _check(TemporalSmoothness(), before, spiked)
        assert verdict.level is VerdictLevel.FLAGGED and verdict.refined is None
        assert "left_wrist" in verdict.reasons[0]

    def test_unknown_action_hides_only_the_offending_keypoint(self) -> None:
        before, after = pose_track(2, fps=FPS)
        spiked = spike_keypoint(after, 0, L_WRIST, dx=150, dy=0)
        refined = _check(TemporalSmoothness(action="unknown"), before, spiked).refined
        assert isinstance(refined, KeypointsResult)
        assert not refined.valid[0, L_WRIST] and refined.valid.sum() == 16
        assert refined.points[0, L_WRIST].tolist() == [0.0, 0.0]

    def test_invalid_options(self) -> None:
        with pytest.raises(ConfigError):
            TemporalSmoothness(action="ignore")  # type: ignore[arg-type]


class TestBoneLengthConsistency:
    def test_fm_pe_05_stretched_limb_between_frames(self) -> None:
        before, after = pose_track(2, fps=FPS)
        stretched = stretch_bone(after, 0, L_KNEE, L_ANKLE, factor=2.0)
        verdict = _check(BoneLengthConsistency(max_asymmetry=10.0), before, stretched)
        assert verdict.level is VerdictLevel.FLAGGED
        assert "left_knee-left_ankle" in verdict.reasons[0] or "left_ankle" in verdict.reasons[0]

    def test_fm_pe_04_left_right_asymmetry_in_one_frame(self) -> None:
        stretched = stretch_bone(pose_result([(0, 0, 200)]), 0, L_ELBOW, L_WRIST, factor=3.0)
        verdict = _check(BoneLengthConsistency(), None, stretched)
        assert verdict.level is VerdictLevel.FLAGGED and "differ" in verdict.reasons[0]

    def test_short_and_hidden_bones_are_ignored(self) -> None:
        result = pose_result([(0, 0, 200)])
        stretched = stretch_bone(result, 0, L_ELBOW, L_WRIST, factor=3.0)
        valid = stretched.valid.copy()
        valid[0, L_WRIST] = False
        hidden = KeypointsResult(
            stream="cam0",
            skeleton="coco17",
            boxes=stretched.boxes,
            box_scores=stretched.box_scores,
            points=stretched.points,
            point_scores=stretched.point_scores,
            valid=valid,
        )
        assert _check(BoneLengthConsistency(), None, hidden).level is VerdictLevel.PASS
        with pytest.raises(ConfigError):
            BoneLengthConsistency(max_change=0.5)


class TestLeftRightSwap:
    def test_fm_pe_06_mirrored_person_is_swapped_back(self) -> None:
        before, after = pose_track(2, fps=FPS)
        verdict = _check(LeftRightSwap(), before, mirror_left_right(after, 0))
        assert verdict.level is VerdictLevel.FLAGGED
        assert isinstance(verdict.refined, KeypointsResult)
        np.testing.assert_allclose(verdict.refined.points, after.points)

    def test_flag_only(self) -> None:
        before, after = pose_track(2, fps=FPS)
        verdict = _check(LeftRightSwap(action="flag"), before, mirror_left_right(after, 0))
        assert verdict.level is VerdictLevel.FLAGGED and verdict.refined is None

    def test_only_the_swapped_person_changes(self) -> None:
        before = pose_result([(0, 0, 200), (400, 0, 200)])
        after = mirror_left_right(pose_result([(4, 0, 200), (404, 0, 200)]), 1)
        refined = _check(LeftRightSwap(), before, after).refined
        assert isinstance(refined, KeypointsResult)
        np.testing.assert_allclose(refined.points[0], after.points[0])
        np.testing.assert_allclose(refined.points[1], pose_result([(404, 0, 200)]).points[0])

    def test_too_few_keypoints_and_options(self) -> None:
        before, after = pose_track(2, fps=FPS)
        valid = np.zeros_like(after.valid)
        valid[0, :2] = True
        sparse = KeypointsResult(
            stream="cam0",
            skeleton="coco17",
            boxes=after.boxes,
            box_scores=after.box_scores,
            points=np.where(valid[..., None], after.points, 0).astype(np.float32),
            point_scores=after.point_scores,
            valid=valid,
        )
        assert _check(LeftRightSwap(), before, sparse).level is VerdictLevel.PASS
        with pytest.raises(ConfigError):
            LeftRightSwap(ratio=1.5)


class TestHelpers:
    def test_association_by_iou(self) -> None:
        before = pose_result([(0, 0, 200), (400, 0, 200)])
        after = pose_result([(410, 0, 200), (8, 0, 200), (900, 0, 50)])
        assert sorted(associate(before, after)) == [(0, 1), (1, 0)]
        assert associate(before, pose_result([])) == []

    def test_previous_skips_other_outputs_and_kinds(self) -> None:
        current = pose_result([(0, 0, 200)])
        obs = image_observation(2, fps=FPS)
        detections = DetectionsResult(
            stream="cam0",
            boxes=np.zeros((0, 4), np.float32),
            scores=np.zeros(0, np.float32),
            class_ids=np.zeros(0, np.int32),
        )
        history = (
            HistoryEntry(obs_id=0, t=image_observation(0, fps=FPS).t, prediction={"pose": current}),
            HistoryEntry(
                obs_id=1, t=image_observation(1, fps=FPS).t, prediction={"pose": detections}
            ),
        )
        ctx = GuardContext(observation=obs, model_id="m", history=history)
        found = previous_keypoints(ctx, "pose", 1.0)
        assert found is not None and found.dt_s == pytest.approx(0.08)  # latest keypoints entry
        assert previous_keypoints(ctx, "other", 1.0) is None

    def test_wrong_kind_and_registration(self) -> None:
        detections = DetectionsResult(
            stream="cam0",
            boxes=np.zeros((0, 4), np.float32),
            scores=np.zeros(0, np.float32),
            class_ids=np.zeros(0, np.int32),
        )
        for rule in RULES:
            assert GUARDRAILS.get(rule.rule_id) is type(rule)
            with pytest.raises(ContractViolation):
                rule.check("pose", detections, _ctx(None))
        with pytest.raises(ConfigError, match="unknown skeleton"):
            pose_result([(0, 0, 1)], skeleton="test-none")


def test_runner_feeds_timestamped_history_to_temporal_rules() -> None:
    track = pose_track(6, fps=FPS)
    track[3] = mirror_left_right(track[3], 0)
    track[5] = spike_keypoint(track[5], 0, L_WRIST, dx=200, dy=0)

    class Poses:
        model_id = "poses"
        input_spec = ScriptedModel().input_spec
        output_spec: Mapping[str, str] = {"pose": KeypointsResult.kind}

        def predict(self, batch: Any) -> list[Any]:
            return [{"pose": track[obs.obs_id]} for obs in batch]

    sink = MemorySink()
    Runner(
        source=ListSource([image_observation(i, fps=FPS) for i in range(6)]),
        model=Poses(),
        guard=GuardChain([LeftRightSwap(), TemporalSmoothness()]),
        sinks=[sink],
        fallback=DefaultFallbackPolicy(),
    ).run()
    rules = {
        r.obs_id: [v.rule_id for v in r.verdicts if v.level is not VerdictLevel.PASS]
        for r in sink.records
    }
    assert rules[3] == ["lr_swap_check"]  # repaired, so smoothness sees a normal pose
    assert rules[5] == ["temporal_smoothness"]
    assert all(not rules[i] for i in (0, 1, 2, 4))


class TestCropOverlap:
    def test_fm_pe_08_overlapping_persons_are_flagged(self) -> None:
        from visionarch.modules.guardrails.rules.pose import CropOverlap

        apart = pose_result([(0, 0, 200), (300, 0, 200)])
        assert _check(CropOverlap(), None, apart).level is VerdictLevel.PASS
        blocker = pose_result([(0, 0, 200), (60, 20, 120), (500, 0, 200)])  # small box inside
        verdict = _check(CropOverlap(), None, blocker)
        assert verdict.level is VerdictLevel.FLAGGED and "[(0, 1)]" in verdict.reasons[0]
        assert _check(CropOverlap(), None, pose_result([(0, 0, 200)])).level is VerdictLevel.PASS
        with pytest.raises(ConfigError):
            CropOverlap(threshold=0)
        detections = DetectionsResult(
            stream="cam0",
            boxes=np.array([[0, 0, 100, 200], [10, 10, 90, 190], [0, 0, 100, 200]], np.float32),
            scores=np.full(3, 0.9, np.float32),
            class_ids=np.array([0, 32, 0], np.int32),  # the ball overlaps but is not a person
        )
        flagged = CropOverlap().check("det", detections, _ctx(None))
        assert "[(0, 2)]" in flagged.reasons[0]

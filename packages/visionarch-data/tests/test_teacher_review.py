from __future__ import annotations

import hashlib
import io
import itertools
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch_data.cli import EXIT_OK, main
from visionarch_data.contracts import (
    ClipEntry,
    ClipManifest,
    FrameSignals,
    MediaInfo,
    ReviewItem,
    ReviewQueue,
)
from visionarch_data.manifest_io import (
    load_queue,
    load_signals,
    save_manifest,
    save_queue,
    save_signals,
)
from visionarch_data.pseudo_label import pseudo_label
from visionarch_data.review_select import SelectionPolicy, review_select

FRAMES = 6


def _teacher_config(tmp_path: Path, **pose_backend_options: Any) -> Path:
    pose_backend: dict[str, Any] = {"type": "fake", "model_uri": "fake://pose"}
    if pose_backend_options:
        pose_backend["options"] = pose_backend_options
    config = {
        "version": 1,
        "source": {"type": "synthetic"},  # replaced per clip
        "model": {
            "type": "top_down_pose",
            "backend": pose_backend,
            "detector": {
                "type": "fake_detector",
                "num_classes": 1,
                "backend": {"type": "fake", "model_uri": "fake://detector"},
            },
            "person_guards": [
                {"type": "geometry_sanity"},
                {"type": "person_cap", "max_persons": 3},
            ],
        },
        "guardrails": [{"type": "keypoint_confidence", "threshold": 0.3}],
        "sinks": [{"type": "jsonl", "path": str(tmp_path / "teacher-audit.jsonl")}],
    }
    path = tmp_path / "teacher.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture
def clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ClipEntry:
    root = tmp_path / "data"
    monkeypatch.setenv("VISIONARCH_DATA", str(root))
    path = root / "volleyball_pose" / "A" / "c1.avi"
    path.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (160, 120))
    rng = np.random.default_rng(3)
    for _ in range(FRAMES):
        writer.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    writer.release()
    return ClipEntry(
        id="volley-a-0001",
        tier="A",
        source="self-recorded",
        license="CC-BY-4.0",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        path="volleyball_pose/A/c1.avi",
        media=MediaInfo(width=160, height=120, fps=25.0, frames=FRAMES),
        consent="yes",
        added="2026-12-01",
    )


class TestPseudoLabel:
    def test_teacher_annotations_and_signals(self, tmp_path: Path, clip: ClipEntry) -> None:
        run = pseudo_label(_teacher_config(tmp_path), [clip], name="teacher-fake")
        annotations = run.annotations
        assert annotations.source == "teacher" and len(annotations.frames) == FRAMES
        first = annotations.frames[0]
        assert first.clip_id == clip.id and first.skeleton == "coco17"
        assert first.provenance.startswith("teacher:top_down[")
        assert len(annotations.config_sha256) == 64
        assert [s.frame for s in run.signals] == list(range(FRAMES))
        assert any("person_cap:flagged" in s.verdicts for s in run.signals)
        assert (tmp_path / "teacher-audit.jsonl").is_file()  # the teacher's own sinks still run
        for frame, signal in zip(annotations.frames, run.signals, strict=True):
            assert len(frame.instances) == signal.instances
            for instance in frame.instances:
                assert set(np.unique(instance.visibility)) <= {0, 2}

    def test_stride_and_threshold(self, tmp_path: Path, clip: ClipEntry) -> None:
        run = pseudo_label(
            _teacher_config(tmp_path), [clip], name="t", stride=2, visible_threshold=1.0
        )
        assert [f.frame for f in run.annotations.frames] == [0, 2, 4]
        assert all(
            (i.visibility == 0).all() or i.score == 1.0  # nothing reaches confidence 1.0
            for f in run.annotations.frames
            for i in f.instances
        )

    def test_failed_frames_become_signals_without_labels(
        self, tmp_path: Path, clip: ClipEntry
    ) -> None:
        config = _teacher_config(tmp_path, faults={"nan_on_calls": [3]})
        run = pseudo_label(config, [clip], name="t")
        assert len(run.annotations.frames) == FRAMES - 1
        missing = [s for s in run.signals if "pose:missing" in s.verdicts]
        assert len(missing) == 1 and missing[0].instances == 0

    def test_invalid_teacher_instances_are_dropped_and_flagged(
        self, tmp_path: Path, clip: ClipEntry
    ) -> None:
        config = _teacher_config(tmp_path)
        data = yaml.safe_load(config.read_text("utf-8"))
        data["model"]["person_guards"] = []  # the fake detector emits inverted boxes
        config.write_text(yaml.safe_dump(data), encoding="utf-8")
        run = pseudo_label(config, [clip], name="t")
        flagged = [s for s in run.signals if "pseudo_label:invalid_instance" in s.verdicts]
        assert flagged
        queue = review_select(run.signals, SelectionPolicy(min_gap=0), name="q")
        assert any("pseudo_label:invalid_instance" in i.reasons for i in queue.items)

    def test_errors(self, tmp_path: Path, clip: ClipEntry) -> None:
        config = _teacher_config(tmp_path)
        with pytest.raises(ConfigError, match="at least one clip"):
            pseudo_label(config, [], name="t")
        with pytest.raises(ConfigError, match="stride"):
            pseudo_label(config, [clip], name="t", stride=0)
        with pytest.raises(ConfigError, match="expected keypoints"):
            pseudo_label(config, [clip], name="t", output="detections")


def _signal(clip: str, frame: int, score: float = 0.9, *verdicts: str) -> FrameSignals:
    return FrameSignals(
        clip_id=clip,
        frame=frame,
        instances=2,
        min_box_score=0.8,
        mean_keypoint_score=score,
        verdicts=verdicts,
    )


class TestReviewSelect:
    def test_priorities_reasons_and_determinism(self) -> None:
        signals = [
            _signal("a", 0),  # confident, no verdicts: not queued
            _signal("a", 10, 0.9, "person_cap:flagged"),
            _signal("a", 20, 0.9, "geometry_sanity:rejected", "person_cap:flagged"),
            _signal("b", 5, 0.2),  # low confidence only
            _signal("b", 6, 0.9, "pose:missing"),
        ]
        queue = review_select(signals, SelectionPolicy(min_gap=0), name="q1")
        assert [(i.clip_id, i.frame) for i in queue.items] == [
            ("a", 20),
            ("b", 6),
            ("b", 5),
            ("a", 10),
        ]
        top = queue.items[0]
        assert top.priority == pytest.approx(1.6)
        assert top.reasons[:2] == ("geometry_sanity:rejected", "person_cap:flagged")
        assert review_select(signals[::-1], SelectionPolicy(min_gap=0), name="q1") == queue

    def test_budget_per_clip_and_gap(self) -> None:
        signals = [_signal("a", f, 0.1) for f in range(20)] + [_signal("b", 0, 0.5)]
        gap = review_select(signals, SelectionPolicy(min_gap=5), name="q")
        a_frames = sorted(i.frame for i in gap.items if i.clip_id == "a")
        assert all(b - a >= 5 for a, b in itertools.pairwise(a_frames))
        capped = review_select(signals, SelectionPolicy(min_gap=0, per_clip=3), name="q")
        assert sum(i.clip_id == "a" for i in capped.items) == 3
        budget = review_select(signals, SelectionPolicy(min_gap=0, budget=2), name="q")
        assert len(budget.items) == 2
        with pytest.raises(ConfigError):
            SelectionPolicy(budget=0)


class TestContractsAndFiles:
    def test_contract_checks(self) -> None:
        with pytest.raises(ContractViolation, match="needs a reason"):
            ReviewItem(clip_id="a", frame=0, priority=1.0, reasons=())
        with pytest.raises(ContractViolation, match="invalid review item"):
            ReviewItem(clip_id="a", frame=-1, priority=1.0, reasons=("x",))
        item = ReviewItem(clip_id="a", frame=0, priority=1.0, reasons=("x",))
        with pytest.raises(ContractViolation, match="queued twice"):
            ReviewQueue(name="q", items=(item, item))
        with pytest.raises(ContractViolation, match="outside"):
            _signal("a", 0, 1.5)
        with pytest.raises(ContractViolation, match="invalid frame signals"):
            FrameSignals(
                clip_id="", frame=0, instances=0, min_box_score=1.0, mean_keypoint_score=1.0
            )
        with pytest.raises(ContractViolation, match="schema"):
            ReviewQueue.from_dict({"schema_version": 3})
        with pytest.raises(ContractViolation, match="invalid review queue"):
            ReviewQueue.from_dict({"schema_version": 1, "name": "q"})

    def test_round_trips(self, tmp_path: Path) -> None:
        signals = (_signal("a", 1, 0.5, "x:flagged"),)
        save_signals(tmp_path / "s.json", signals)
        assert load_signals(tmp_path / "s.json") == signals
        queue = review_select(signals, SelectionPolicy(), name="q")
        save_queue(tmp_path / "q.json", queue)
        assert load_queue(tmp_path / "q.json") == queue
        (tmp_path / "bad.json").write_text('{"schema_version": 2}', encoding="utf-8")
        with pytest.raises(ConfigError, match="schema"):
            load_signals(tmp_path / "bad.json")
        with pytest.raises(ConfigError, match="schema"):
            load_queue(tmp_path / "bad.json")
        (tmp_path / "bad2.json").write_text('{"schema_version": 1, "signals": [{}]}', "utf-8")
        with pytest.raises(ConfigError, match="invalid frame signals"):
            load_signals(tmp_path / "bad2.json")
        (tmp_path / "list.json").write_text("[]", encoding="utf-8")
        with pytest.raises(ConfigError, match="JSON object"):
            load_signals(tmp_path / "list.json")
        with pytest.raises(ConfigError, match="cannot read"):
            load_signals(tmp_path / "missing.json")


def test_cli_pseudo_label_and_review(tmp_path: Path, clip: ClipEntry) -> None:
    manifest = tmp_path / "clips.yaml"
    save_manifest(manifest, ClipManifest(project="volleyball_pose", clips=(clip,)))
    out, err = io.StringIO(), io.StringIO()
    args = [
        "pseudo-label", "--config", str(_teacher_config(tmp_path)), "--manifest", str(manifest),
        "--name", "teacher-fake", "--out", str(tmp_path / "t.json"),
        "--signals", str(tmp_path / "s.json"), "--clips", clip.id,
    ]  # fmt: skip
    assert main(args, out=out, err=err) == EXIT_OK, err.getvalue()
    assert f"{FRAMES} frames labelled in 1 clip(s)" in out.getvalue()
    out = io.StringIO()
    args = [
        "review-select", "--signals", str(tmp_path / "s.json"), "--name", "q",
        "--out", str(tmp_path / "q.json"), "--min-gap", "0",
    ]  # fmt: skip
    assert main(args, out=out, err=err) == EXIT_OK, err.getvalue()
    assert "frame(s) queued" in out.getvalue()
    assert load_queue(tmp_path / "q.json").name == "q"

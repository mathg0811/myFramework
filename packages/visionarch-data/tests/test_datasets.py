from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch_data.cli import EXIT_CONFIG, EXIT_OK, main
from visionarch_data.contracts import (
    AnnotationSet,
    ClipEntry,
    ClipManifest,
    DatasetVersion,
    FrameAnnotation,
    MediaInfo,
    PoseInstance,
)
from visionarch_data.curate import SplitPolicy, assign_splits, curate, merge
from visionarch_data.export import export_coco
from visionarch_data.manifest_io import (
    load_annotations,
    load_dataset,
    save_annotations,
    save_dataset,
    save_manifest,
)

K = 17
CLIPS = [f"clip-{i:02d}" for i in range(12)]


def _instance(x: float = 10.0, score: float | None = None, hidden: int = 0) -> PoseInstance:
    visibility = np.full(K, 2, np.int8)
    visibility[:hidden] = 0
    points = np.stack([np.linspace(x, x + 20, K), np.linspace(5, 40, K)], axis=-1)
    return PoseInstance(
        box=np.array([x, 5, x + 20, 40], np.float32),
        points=points.astype(np.float32),
        visibility=visibility,
        score=score,
    )


def _frame(clip: str, frame: int, provenance: str = "teacher:rtmpose-x", x: float = 10.0) -> Any:
    score = 0.8 if provenance.startswith("teacher") else None
    return FrameAnnotation(
        clip_id=clip,
        frame=frame,
        skeleton="coco17",
        instances=(_instance(x, score),),
        provenance=provenance,
    )


def _teacher(clips: list[str] = CLIPS, frames: int = 2) -> AnnotationSet:
    return AnnotationSet(
        name="teacher",
        source="teacher",
        frames=tuple(_frame(c, f) for c in clips for f in range(frames)),
    )


def _manifest(clips: list[str] = CLIPS, root: Path | None = None) -> ClipManifest:
    entries = []
    for i, clip in enumerate(clips):
        digest = f"{i:064x}"
        if root is not None:
            digest = _write_clip(root / f"{clip}.avi")
        entries.append(
            ClipEntry(
                id=clip,
                tier="A",
                source="self-recorded",
                license="CC-BY-4.0",
                sha256=digest,
                path=f"{clip}.avi",
                media=MediaInfo(width=64, height=48, fps=25.0, frames=4),
                consent="yes",
                added="2026-12-01",
            )
        )
    return ClipManifest(project="volleyball_pose", clips=tuple(entries))


def _write_clip(path: Path) -> str:
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (64, 48))
    for i in range(4):
        writer.write(
            np.full((48, 64, 3), (40 * i + len(path.stem) * 7 + ord(path.stem[-1])) % 256, np.uint8)
        )
    writer.release()
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestAnnotationContracts:
    def test_round_trip_and_hash(self) -> None:
        teacher = _teacher(CLIPS[:2])
        again = AnnotationSet.from_dict(json.loads(json.dumps(teacher.to_dict())))
        assert again.content_sha256() == teacher.content_sha256()
        assert again.frames[0].instances[0].score == pytest.approx(0.8)
        reordered = AnnotationSet(name="other", source="teacher", frames=teacher.frames[::-1])
        assert reordered.content_sha256() == teacher.content_sha256()  # order and name ignored

    def test_unlabelled_keypoints_are_zeroed(self) -> None:
        instance = _instance(hidden=3)
        assert (instance.points[:3] == 0).all() and not instance.points.flags.writeable

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"box": np.array([5, 5, 1, 1], np.float32)}, "invalid box"),
            ({"visibility": np.full(K, 3, np.int8)}, "0, 1, or 2"),
            ({"points": np.zeros((K, 3), np.float32)}, r"\(K, 2\)"),
            ({"score": 1.5}, "outside"),
        ],
    )
    def test_invalid_instances(self, change: dict[str, Any], message: str) -> None:
        base = _instance()
        fields = {"box": base.box, "points": base.points, "visibility": base.visibility, **change}
        with pytest.raises(ContractViolation, match=message):
            PoseInstance(**fields)
        nan = base.points.copy()
        nan[0, 0] = np.nan
        with pytest.raises(ContractViolation, match="finite"):
            PoseInstance(box=base.box, points=nan, visibility=base.visibility)

    def test_invalid_frames_and_sets(self) -> None:
        with pytest.raises(ContractViolation, match="frame index"):
            _frame("c", -1)
        with pytest.raises(ContractViolation, match="provenance"):
            _frame("c", 0, provenance="robot")
        with pytest.raises(ContractViolation, match="skeleton"):
            FrameAnnotation(
                clip_id="c", frame=0, skeleton="nope", instances=(), provenance="human:me"
            )
        short = PoseInstance(
            box=np.zeros(4, np.float32),
            points=np.zeros((5, 2), np.float32),
            visibility=np.zeros(5, np.int8),
        )
        with pytest.raises(ContractViolation, match="17 keypoints"):
            FrameAnnotation(
                clip_id="c", frame=0, skeleton="coco17", instances=(short,), provenance="human:me"
            )
        with pytest.raises(ContractViolation, match="annotated twice"):
            AnnotationSet(name="x", source="teacher", frames=(_frame("c", 0), _frame("c", 0)))
        with pytest.raises(ContractViolation, match="must come from the human"):
            AnnotationSet(name="x", source="human", frames=(_frame("c", 0),))
        with pytest.raises(ContractViolation, match="unknown source"):
            AnnotationSet(name="x", source="robot", frames=())  # type: ignore[arg-type]
        with pytest.raises(ContractViolation, match="schema"):
            AnnotationSet.from_dict({"schema_version": 5})
        with pytest.raises(ContractViolation, match="invalid annotation set"):
            AnnotationSet.from_dict({"schema_version": 1, "name": "x"})


class TestDatasetContract:
    def _version(self, **overrides: Any) -> DatasetVersion:
        fields: dict[str, Any] = {
            "name": "volleyball-pose",
            "version": 1,
            "project": "volleyball_pose",
            "skeleton": "coco17",
            "splits": {"b": "train", "a": "eval"},
            "clips_sha256": {"a": "1" * 64, "b": "2" * 64},
            "sources": {"teacher": "3" * 64},
            "frames": {"train": 2, "eval": 1},
            "split_sha256": {"eval": "4" * 64},
        }
        fields.update(overrides)
        return DatasetVersion(**fields)

    def test_round_trip(self) -> None:
        version = self._version()
        again = DatasetVersion.from_dict(version.to_dict())
        assert again.to_dict() == version.to_dict()
        assert list(version.splits) == ["a", "b"] and version.clips("eval") == ["a"]

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"version": 0}, "invalid name or version"),
            ({"splits": {}, "clips_sha256": {}}, "no clips"),
            ({"splits": {"a": "test", "b": "train"}}, "splits must be"),
            ({"clips_sha256": {"a": "1" * 64}}, "exactly one media hash"),
            ({"sources": {"t": "xyz"}}, "hashes must be"),
            ({"frames": {"holdout": 1}}, "unknown split"),
        ],
    )
    def test_invalid(self, overrides: dict[str, Any], message: str) -> None:
        with pytest.raises(ContractViolation, match=message):
            self._version(**overrides)

    def test_schema(self) -> None:
        with pytest.raises(ContractViolation, match="schema"):
            DatasetVersion.from_dict({"schema_version": 2})
        with pytest.raises(ContractViolation, match="invalid dataset version"):
            DatasetVersion.from_dict({"schema_version": 1})


class TestCurate:
    def test_reproducible_per_clip_splits(self) -> None:
        first = curate(_manifest(), [_teacher()], name="vp", version=1).version
        again = curate(_manifest(), [_teacher()], name="vp", version=1).version
        assert first.to_dict() == again.to_dict()  # M3 exit criterion: same inputs, same hashes
        assert set(first.splits.values()) <= {"train", "val", "eval"} and first.clips("eval")
        assert sum(first.frames.values()) == 24

    def test_human_annotations_win(self) -> None:
        human = AnnotationSet(
            name="human",
            source="human",
            frames=(_frame(CLIPS[0], 0, provenance="human:ann1", x=30.0),),
        )
        frames = merge([human, _teacher()])
        assert len(frames) == 24
        winner = next(f for f in frames if f.key == (CLIPS[0], 0))
        assert winner.provenance == "human:ann1"

    def test_explicit_eval_clips_and_new_clips(self) -> None:
        policy = SplitPolicy(eval_clips=(CLIPS[0], CLIPS[1]), eval_fraction=0.0)
        v1 = curate(_manifest(), [_teacher()], name="vp", version=1, policy=policy).version
        assert v1.clips("eval") == CLIPS[:2]
        more = [*CLIPS, "clip-new"]
        v2 = curate(_manifest(more), [_teacher(more)], name="vp", version=2, previous=v1).version
        assert v2.clips("eval") == CLIPS[:2]  # frozen; the new clip never enters eval
        assert v2.splits["clip-new"] in ("train", "val")
        assert {c: v2.splits[c] for c in CLIPS} == dict(v1.splits)  # existing clips stay put

    def test_frozen_eval_annotations(self) -> None:
        policy = SplitPolicy(eval_clips=(CLIPS[0],))
        v1 = curate(_manifest(), [_teacher()], name="vp", version=1, policy=policy).version
        corrected = AnnotationSet(
            name="human",
            source="human",
            frames=(_frame(CLIPS[0], 0, provenance="human:ann1", x=50.0),),
        )
        with pytest.raises(ConfigError, match="eval annotations changed"):
            curate(_manifest(), [corrected, _teacher()], name="vp", version=2, previous=v1)
        v2 = curate(
            _manifest(), [corrected, _teacher()], name="vp", version=2, previous=v1, unfreeze=True
        ).version
        assert v2.split_sha256["eval"] != v1.split_sha256["eval"]
        with pytest.raises(ConfigError, match="frozen"):
            curate(
                _manifest(),
                [_teacher()],
                name="vp",
                version=2,
                previous=v1,
                policy=SplitPolicy(eval_clips=(CLIPS[1],)),
            )
        with pytest.raises(ConfigError, match="greater than"):
            curate(_manifest(), [_teacher()], name="vp", version=1, previous=v1)

    def test_frozen_eval_media(self) -> None:
        policy = SplitPolicy(eval_clips=(CLIPS[0],))
        v1 = curate(_manifest(), [_teacher()], name="vp", version=1, policy=policy).version
        changed = _manifest()
        clips = list(changed.clips)
        from dataclasses import replace

        clips[0] = replace(clips[0], sha256="f" * 64)
        with pytest.raises(ConfigError, match="media changed"):
            curate(
                replace(changed, clips=tuple(clips)),
                [_teacher()],
                name="vp",
                version=2,
                previous=v1,
            )
        dropped = [c for c in CLIPS if c != CLIPS[0]]
        with pytest.raises(ConfigError, match="eval clips changed"):
            curate(_manifest(), [_teacher(dropped)], name="vp", version=2, previous=v1)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"sets": []}, "at least one"),
            ({"sets": [AnnotationSet(name="e", source="teacher", frames=())]}, "no frames"),
            ({"manifest": _manifest(CLIPS[:3])}, "missing from the manifest"),
            ({"policy": SplitPolicy(eval_clips=("ghost",))}, "without annotations"),
            ({"policy": SplitPolicy(eval_fraction=0.0)}, "no clip landed in eval"),
        ],
    )
    def test_errors(self, kwargs: dict[str, Any], message: str) -> None:
        args: dict[str, Any] = {"manifest": _manifest(), "sets": [_teacher()], **kwargs}
        with pytest.raises(ConfigError, match=message):
            curate(
                args["manifest"],
                args["sets"],
                name="vp",
                version=1,
                policy=args.get("policy", SplitPolicy()),
            )

    def test_policy_and_skeleton_checks(self) -> None:
        with pytest.raises(ConfigError, match="fractions"):
            SplitPolicy(eval_fraction=1.0)
        with pytest.raises(ConfigError, match="no training clips"):
            SplitPolicy(eval_fraction=0.6, val_fraction=0.5)
        from dataclasses import replace

        from visionarch.shared.core.skeletons import COCO17, SKELETONS

        SKELETONS.add("test-other", replace(COCO17, name="test-other"))
        try:
            other = AnnotationSet(
                name="o",
                source="human",
                frames=(
                    FrameAnnotation(
                        clip_id=CLIPS[5],
                        frame=9,
                        skeleton="test-other",
                        instances=(),
                        provenance="human:x",
                    ),
                ),
            )
            with pytest.raises(ConfigError, match="mix skeletons"):
                curate(_manifest(), [other, _teacher()], name="vp", version=1)
        finally:
            SKELETONS._items.pop("test-other")
        assert assign_splits(["a"], SplitPolicy(eval_clips=("a",)), None) == {"a": "eval"}


class TestExport:
    def test_coco_files(self, tmp_path: Path) -> None:
        clips = CLIPS[:3]
        manifest = _manifest(clips, root=tmp_path / "data")
        policy = SplitPolicy(eval_clips=(clips[0],), val_fraction=0.0)
        hidden = AnnotationSet(
            name="human",
            source="human",
            frames=(
                FrameAnnotation(
                    clip_id=clips[1],
                    frame=1,
                    skeleton="coco17",
                    instances=(_instance(hidden=2),),
                    provenance="human:ann1",
                ),
            ),
        )
        result = curate(manifest, [hidden, _teacher(clips)], name="vp", version=1, policy=policy)
        written = export_coco(
            result.version,
            result.merged,
            manifest,
            data_root=tmp_path / "data",
            out_dir=tmp_path / "export",
        )
        assert set(written) == {"train", "eval"}
        coco = json.loads(written["train"].read_text(encoding="utf-8"))
        assert len(coco["images"]) == 4 and len(coco["annotations"]) == 4
        assert coco["categories"][0]["skeleton"][0] == [16, 14]  # 1-based COCO edges
        first = coco["images"][0]
        assert (tmp_path / "export" / first["file_name"]).is_file()
        assert first["width"] == 64 and first["height"] == 48
        human = next(a for a in coco["annotations"] if a["num_keypoints"] == K - 2)
        assert human["keypoints"][:6] == [0.0, 0.0, 0, 0.0, 0.0, 0]
        assert human["bbox"] == [10.0, 5.0, 20.0, 35.0] and human["area"] == 700.0
        assert coco["info"]["split_sha256"] == result.version.split_sha256["train"]

    def test_export_checks(self, tmp_path: Path) -> None:
        clips = CLIPS[:2]
        manifest = _manifest(clips, root=tmp_path / "data")
        policy = SplitPolicy(eval_clips=(clips[0],))
        result = curate(manifest, [_teacher(clips)], name="vp", version=1, policy=policy)
        other = _teacher(clips, frames=1)
        with pytest.raises(ConfigError, match="do not match"):
            export_coco(
                result.version, other, manifest, data_root=tmp_path / "data", out_dir=tmp_path
            )
        stranger = _teacher(["clip-zz"])
        with pytest.raises(ConfigError, match="outside the dataset"):
            export_coco(
                result.version, stranger, manifest, data_root=tmp_path / "data", out_dir=tmp_path
            )
        (tmp_path / "data" / f"{clips[0]}.avi").unlink()
        with pytest.raises(ConfigError, match="media missing"):
            export_coco(
                result.version,
                result.merged,
                manifest,
                data_root=tmp_path / "data",
                out_dir=tmp_path,
            )
        long = AnnotationSet(name="t", source="teacher", frames=(_frame(clips[1], 99),))
        long_result = curate(
            manifest, [long], name="vp", version=1, policy=SplitPolicy(eval_clips=(clips[1],))
        )
        with pytest.raises(ConfigError, match="could not be read"):
            export_coco(
                long_result.version,
                long_result.merged,
                manifest,
                data_root=tmp_path / "data",
                out_dir=tmp_path,
            )


class TestFilesAndCli:
    def test_files_round_trip(self, tmp_path: Path) -> None:
        teacher = _teacher(CLIPS[:2])
        save_annotations(tmp_path / "t.json", teacher)
        assert load_annotations(tmp_path / "t.json").content_sha256() == teacher.content_sha256()
        version = curate(
            _manifest(),
            [_teacher()],
            name="vp",
            version=1,
            policy=SplitPolicy(eval_clips=("clip-00",)),
        ).version
        save_dataset(tmp_path / "d.yaml", version)
        assert load_dataset(tmp_path / "d.yaml").to_dict() == version.to_dict()
        (tmp_path / "bad.json").write_text("{", encoding="utf-8")
        with pytest.raises(ConfigError, match="cannot read annotations"):
            load_annotations(tmp_path / "bad.json")
        (tmp_path / "bad2.json").write_text('{"schema_version": 7}', encoding="utf-8")
        with pytest.raises(ConfigError, match="schema"):
            load_annotations(tmp_path / "bad2.json")
        (tmp_path / "bad.yaml").write_text("schema_version: 7\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="schema"):
            load_dataset(tmp_path / "bad.yaml")

    def test_curate_and_export_commands(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "data"
        monkeypatch.setenv("VISIONARCH_DATA", str(root))
        clips = CLIPS[:3]
        save_manifest(tmp_path / "clips.yaml", _manifest(clips, root=root))
        save_annotations(root / "teacher.json", _teacher(clips))
        out, err = io.StringIO(), io.StringIO()
        args = [
            "curate", "--manifest", str(tmp_path / "clips.yaml"),
            "--annotations", str(root / "teacher.json"), "--name", "vp", "--version", "1",
            "--out", str(tmp_path / "vp-1.yaml"), "--merged", str(root / "vp-1.json"),
            "--eval-clips", clips[0],
        ]  # fmt: skip
        assert main(args, out=out, err=err) == EXIT_OK, err.getvalue()
        assert "eval      1 clips      2 frames" in out.getvalue()
        out = io.StringIO()
        args = [
            "export", "--dataset", str(tmp_path / "vp-1.yaml"),
            "--manifest", str(tmp_path / "clips.yaml"), "--merged", str(root / "vp-1.json"),
            "--out", str(root / "export"),
        ]  # fmt: skip
        assert main(args, out=out, err=err) == EXIT_OK, err.getvalue()
        assert "person_keypoints_eval.json" in out.getvalue()
        bad = [
            "curate", "--manifest", str(tmp_path / "clips.yaml"), "--annotations",
            str(root / "teacher.json"), "--name", "vp", "--version", "1", "--out",
            str(tmp_path / "x.yaml"), "--merged", str(root / "x.json"), "--eval-fraction", "0",
        ]  # fmt: skip
        assert main(bad, out=io.StringIO(), err=err) == EXIT_CONFIG

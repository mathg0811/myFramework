from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from visionarch.adapters.io.sources.coco_images import CocoImagesSource
from visionarch.apps.cli import EXIT_CONFIG, EXIT_OK, main
from visionarch.apps.testing.injection import STANDING_COCO17
from visionarch.modules.evaluation.coco import evaluate_records, load_coco_truth
from visionarch.shared.core import (
    TASK_MODELS,
    ConfigError,
    Image,
    KeypointsResult,
    Observation,
    ObservationSpec,
    SourceError,
    StreamSpec,
)

pytestmark = pytest.mark.unit

K = 17


def _dataset(tmp_path: Path, images: int = 3) -> Path:
    """COCO keypoints export layout: annotations/x.json and images/... with one person each."""
    root = tmp_path / "export"
    (root / "annotations").mkdir(parents=True)
    coco: dict[str, Any] = {"images": [], "annotations": [], "categories": [{"id": 1}]}
    for i in range(images):
        name = f"images/eval/img_{i}.jpg"
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / name), np.full((240, 320, 3), 60 * i, np.uint8))
        coco["images"].append({"id": 10 + i, "file_name": name, "width": 320, "height": 240})
        height, x0, y0 = 150.0, 40.0 + 30 * i, 20.0
        points = STANDING_COCO17 * height + (x0, y0)
        keypoints: list[float] = []
        for k, (x, y) in enumerate(points):
            keypoints += [float(x), float(y), 0 if (i == 1 and k < 3) else 2]
        coco["annotations"].append(
            {
                "id": i + 1,
                "image_id": 10 + i,
                "category_id": 1,
                "bbox": [x0, y0, height, height],
                "area": height * height * 0.5,
                "iscrowd": 0,
                "keypoints": keypoints,
                "num_keypoints": K - (3 if i == 1 else 0),
            }
        )
    coco["annotations"].append(  # a crowd region: ignored
        {"id": 99, "image_id": 10, "bbox": [0, 0, 10, 10], "iscrowd": 1, "keypoints": [0] * 3 * K}
    )
    path = root / "annotations" / "person_keypoints_eval.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    return path


class Oracle:
    """A 'model' that predicts the ground truth of each image (perfect predictions)."""

    def __init__(self, *, annotations: str, shift: float = 0.0) -> None:
        self._truth = load_coco_truth(annotations)
        self._shift = shift
        self.model_id = "oracle"
        self.input_spec = ObservationSpec((StreamSpec("cam0", Image),))
        self.output_spec: Mapping[str, str] = {"pose": KeypointsResult.kind}

    def predict(self, batch: Sequence[Observation]) -> list[dict[str, KeypointsResult]]:
        out = []
        for obs in batch:
            truth = self._truth[obs.obs_id]
            n = len(truth.points)
            out.append(
                {
                    "pose": KeypointsResult(
                        stream="cam0",
                        skeleton="coco17",
                        boxes=truth.boxes.astype(np.float32),
                        box_scores=np.full(n, 0.9, np.float32),
                        points=(truth.points + self._shift).astype(np.float32),
                        point_scores=np.full((n, K), 0.9, np.float32),
                        valid=np.ones((n, K), bool),
                    )
                }
            )
        return out


@pytest.fixture
def oracle() -> Any:
    TASK_MODELS.add("test-oracle", Oracle)
    yield
    TASK_MODELS._items.pop("test-oracle")


def _config(tmp_path: Path, annotations: Path, **model: Any) -> Path:
    data = {
        "source": {"type": "synthetic"},
        "model": {"type": "test-oracle", "annotations": str(annotations), **model},
        "sinks": [{"type": "jsonl", "path": str(tmp_path / "out.jsonl")}],
    }
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


class TestSource:
    def test_reads_images_in_id_order(self, tmp_path: Path) -> None:
        source = CocoImagesSource(str(_dataset(tmp_path)), limit=2)
        assert source.info.length == 2 and source.info.source_id == "person_keypoints_eval"
        source.open()
        first, second = source.read(), source.read()
        assert first is not None and second is not None and source.read() is None
        assert (first.obs_id, second.obs_id) == (10, 11)
        assert second.t.seconds_since(first.t) == 1.0
        assert first.image("cam0").pixels.shape == (240, 320, 3)
        source.close()

    def test_errors(self, tmp_path: Path) -> None:
        annotations = _dataset(tmp_path)
        with pytest.raises(ConfigError, match="cannot read COCO images"):
            CocoImagesSource(str(tmp_path / "missing.json"))
        with pytest.raises(ConfigError, match="limit"):
            CocoImagesSource(str(annotations), limit=0)
        source = CocoImagesSource(str(annotations), image_root=str(tmp_path))
        with pytest.raises(SourceError, match="before open"):
            source.read()
        source.open()
        with pytest.raises(SourceError, match="cannot read image"):
            source.read()


class TestEvaluation:
    def test_truth_loading(self, tmp_path: Path) -> None:
        truth = load_coco_truth(_dataset(tmp_path))
        assert sorted(truth) == [10, 11, 12]
        assert len(truth[10].points) == 1  # the crowd region is ignored
        assert truth[11].visible[0, :3].tolist() == [False, False, False]
        assert truth[10].areas[0] == pytest.approx(150 * 150 * 0.5)
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "images": [{"id": 1}],
                    "annotations": [
                        {"id": 1, "image_id": 1, "keypoints": [1, 2, 2], "bbox": [0, 0, 1, 1]}
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="does not have 17 keypoints"):
            load_coco_truth(bad)
        with pytest.raises(ConfigError, match="cannot read COCO"):
            load_coco_truth(tmp_path / "missing.json")

    def test_perfect_pipeline_scores_one_end_to_end(self, tmp_path: Path, oracle: Any) -> None:
        from visionarch.apps.bench.accuracy import evaluate_pipeline

        annotations = _dataset(tmp_path)
        report = evaluate_pipeline(_config(tmp_path, annotations), annotations)
        assert report["ap"] == pytest.approx(1.0) and report["pck_0.05"] == pytest.approx(1.0)
        assert report["images"] == 3 and report["instances"] == 3
        assert report["model_ids"] == ["oracle"]
        limited = evaluate_pipeline(_config(tmp_path, annotations), annotations, limit=1)
        assert limited["images"] == 1

    def test_shifted_predictions_lose_accuracy(self, tmp_path: Path, oracle: Any) -> None:
        from visionarch.apps.bench.accuracy import evaluate_pipeline

        annotations = _dataset(tmp_path)
        report = evaluate_pipeline(_config(tmp_path, annotations, shift=6.0), annotations)
        assert 0 < report["ap"] < 1 and report["pck_0.05"] < report["pck_0.1"]

    def test_missing_predictions_and_wrong_kind(self, tmp_path: Path) -> None:
        truth = load_coco_truth(_dataset(tmp_path))
        empty = evaluate_records([], truth)
        assert empty["ap"] == 0.0 and empty["images_with_predictions"] == 0
        from visionarch.shared.core import DetectionsResult, ResultRecord, Timestamp

        record = ResultRecord(
            obs_id=10,
            source_id="s",
            t=Timestamp(0, "s"),
            model_id="m",
            predictions={
                "pose": DetectionsResult(
                    stream="cam0",
                    boxes=np.zeros((0, 4), np.float32),
                    scores=np.zeros(0, np.float32),
                    class_ids=np.zeros(0, np.int32),
                )
            },
        )
        with pytest.raises(ConfigError, match="not coco17 keypoints"):
            evaluate_records([record], truth)


def test_cli(tmp_path: Path, oracle: Any) -> None:
    annotations = _dataset(tmp_path)
    config = _config(tmp_path, annotations)
    out, err = io.StringIO(), io.StringIO()
    target = tmp_path / "acc.md"
    code = main(
        ["eval", "coco", str(config), str(annotations), "--out", str(target)], out=out, err=err
    )
    assert code == EXIT_OK, err.getvalue()
    assert "| 100.0% | 100.0% | 100.0% |" in out.getvalue() and target.is_file()
    code = main(
        ["eval", "coco", str(config), str(annotations), "--json"],
        out=(out := io.StringIO()),
        err=err,
    )
    assert json.loads(out.getvalue())["kind"] == "visionarch.coco_evaluation"
    code = main(["eval", "coco", str(config), str(tmp_path / "none.json")], out=out, err=err)
    assert code == EXIT_CONFIG

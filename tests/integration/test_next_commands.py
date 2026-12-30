"""The commands of the target architecture, from configuration file to result, on real files.

Only PyTorch is replaced; ONNX Runtime, OpenCV, FastAPI, and the file formats are real.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from visionarch.adapters.files import read_document, write_document
from visionarch.apps.main import main
from visionarch.apps.serve.main import create_app
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.types import Head, Label, Sample

Write = Callable[[str, dict[str, Any]], str]
RED = {"xyxy_px": np.array([[16.0, 8, 24, 16]]), "score": np.ones(1), "class_id": np.zeros(1, int)}
FALLBACK = {
    "max_attempts": 1,
    "on_transient": "miss",
    "on_invalid_output": "miss",
    "on_unavailable": "stop",
}


@pytest.fixture
def write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Write:
    """Write a configuration file into the working folder."""
    monkeypatch.chdir(tmp_path)

    def save(name: str, content: dict[str, Any]) -> str:
        base = {"schema_version": 1, "machine": {"root": "work", "threads": 1}}
        Path(name).write_text(yaml.safe_dump(base | content), encoding="utf-8")
        return name

    return save


def red_image() -> np.ndarray:
    """Black with one red cell, BGR."""
    image = np.zeros((48, 64, 3), np.uint8)
    image[8:16, 16:24] = (0, 0, 255)
    return image


def red_video(path: str, frames: int = 6) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (64, 48))
    for _ in range(frames):
        writer.write(red_image())
    writer.release()


def build_config(bound: float = 0.9) -> dict[str, Any]:
    shares = {"train": 0.4, "val": 0.2, "test": 0.4}
    ap50 = {"metric": "red/ap50", "higher_is_better": True, "bound": bound}
    return {
        "data": {
            "name": "red",
            "version": "1",
            "samples": "data/samples.json",
            "shares": shares,
            "candidates": [{"sample_id": f"s{i}", "seq": 0, "priority": 1.0} for i in range(12)],
            "review": {"budget": 20, "per_sample": 1, "min_gap": 1},
        },
        "model": {
            "name": "red",
            "backbone": "tiny_conv",
            "inputs": [{"name": "image", "kind": "image", "shape": [48, 64, 3]}],
            "heads": [{"name": "red", "kind": "boxes", "labels": ["red"]}],
        },
        "train": {"loss_weights": {"red": 1.0}, "epochs": 2},
        "optimize": {"precision": "fp16", "format": "onnx"},
        "check": {
            "metrics": [{"type": "coco_boxes", "params": {"head": "red"}}],
            "limits": [ap50],
            "tolerances": {"red.xyxy_px": 0.5, "red.score": 0.02},
        },
    }


def ingest(write: Write) -> None:
    items = []
    for i in range(12):
        red_video(f"{i}.avi", frames=1)
        items.append({"sample_id": f"s{i}", "group_id": f"g{i}", "uris": [f"{i}.avi"]})
    assert main(["ingest", write("ingest.yaml", {"output": "data", "items": items})]) == 0


def answer_labels() -> None:
    (request,) = Path("work/labelling").glob("*/request.json")
    samples = read_document(tuple[Sample, ...], Path("data/samples.json"))
    labels = tuple(Label(s.sample_id, 0, "red", Head("boxes", RED), "human:a") for s in samples)
    write_document(request.with_name("labels.json"), labels)


@pytest.fixture
def released(write: Write, without_torch: None, capsys: pytest.CaptureFixture[str]) -> Write:
    """A model that went through the whole building flow, with a person at both stops."""
    ingest(write)
    config = write("build.yaml", build_config())
    capsys.readouterr()
    for expected in ("wait_labels", "wait_labels"):
        assert main(["build", config]) == 0
        assert json.loads(capsys.readouterr().out)["stage"] == expected
    answer_labels()
    assert main(["build", config]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["stage"] == "wait_approval"
    assert result["metrics"]["red/ap50"] == pytest.approx(1.0)
    assert not Path("work/models").exists()
    assert main(["build", "approve", config]) == 0
    assert main(["build", "approve", config]) == 2  # nothing left to approve
    capsys.readouterr()
    return write


def run_config(**changes: Any) -> dict[str, Any]:
    return {
        "source": {"type": "video_file", "params": {"path": "in.avi"}},
        "predict": {"type": "model", "params": {"model": "red@1"}},
        "heads": ["red"],
        "analyzers": [{"type": "iou_tracker", "params": {"head": "red"}}],
        "fallback": FALLBACK,
        "sinks": [
            {"type": "jsonl", "params": {"path": "out.jsonl"}},
            {"type": "overlay", "params": {"path": "out.mp4"}},
        ],
        "report": "report.json",
    } | changes


@pytest.mark.integration
def test_a_started_build_refuses_a_changed_configuration(
    write: Write, without_torch: None, capsys: pytest.CaptureFixture[str]
) -> None:
    ingest(write)
    main(["build", write("build.yaml", build_config())])
    assert main(["build", write("build.yaml", build_config(bound=0.1))]) == 2
    assert "data.version" in capsys.readouterr().err


@pytest.mark.integration
def test_a_candidate_can_be_tried_before_approval(
    write: Write, without_torch: None, capsys: pytest.CaptureFixture[str]
) -> None:
    ingest(write)
    config = write("build.yaml", build_config())
    main(["build", config])
    red_video("in.avi")
    trial = {"predict": {"type": "model", "params": {"model": "work/red-1-state.json"}}}
    run = write("run.yaml", run_config(**trial))
    assert main(["run", run]) == 2  # still waiting for labels
    answer_labels()
    main(["build", config])
    capsys.readouterr()
    assert main(["run", run]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["new"] == 6
    assert not Path("work/models").exists()


@pytest.mark.integration
def test_released_model_runs_on_a_video(
    released: Write, capsys: pytest.CaptureFixture[str]
) -> None:
    red_video("in.avi")
    assert main(["run", released("run.yaml", run_config())]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["summary"] == {"steps": 6, "new": 6, "held": 0, "missing": 0, "events": 1}
    rows = [json.loads(line) for line in Path("out.jsonl").read_text().splitlines()]
    boxes = rows[0]["prediction"]["heads"]["red"]["arrays"]["xyxy_px"]["data"]
    np.testing.assert_allclose(boxes, RED["xyxy_px"])
    assert rows[-1]["closing_events"][0]["name"] == "track"
    assert Path("out.mp4").stat().st_size > 0
    assert Path("report.json").exists()


@pytest.mark.integration
def test_accuracy_and_latency_of_a_released_model(
    released: Write, capsys: pytest.CaptureFixture[str]
) -> None:
    red_video("in.avi")
    (labels,) = Path("work/labelling").glob("*/labels.json")
    config = {
        "predict": {"type": "model", "params": {"model": "red@1"}},
        "dataset": "red@1",
        "samples": "data/samples.json",
        "labels": str(labels),
        "metrics": [{"type": "coco_boxes", "params": {"head": "red"}}],
        "report": "accuracy.json",
    }
    assert main(["evaluate", released("evaluate.yaml", config)]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["red/ap50"] == pytest.approx(1.0)
    bench = ["bench", released("run.yaml", run_config()), "--repeats", "3", "--warmup", "1"]
    assert main([*bench, "--out", "latency.json"]) == 0
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert 0 < metrics["latency_p50_s"] <= metrics["latency_p99_s"]


def server(write: Write) -> str:
    return write("serve.yaml", run_config(source=None, sinks=[], report=""))


@pytest.mark.integration
def test_closing_a_source_returns_its_open_tracks_and_starts_anew(released: Write) -> None:
    content = cv2.imencode(".png", red_image())[1].tobytes()
    with TestClient(create_app(server(released))) as client:
        client.post("/v1/steps/cam", content=content)
        (event,) = client.delete("/v1/steps/cam").json()["closing_events"]
        assert event["name"] == "track"
        assert client.delete("/v1/steps/cam").status_code == 404
        assert client.post("/v1/steps/cam", content=content).json()["seq"] == 0


@pytest.mark.integration
def test_an_idle_source_makes_room_but_one_in_use_does_not(
    released: Write, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    monkeypatch.setattr("visionarch.apps.serve.main.MAX_SOURCES", 1)
    content = cv2.imencode(".png", red_image())[1].tobytes()
    with TestClient(create_app(server(released))) as client:
        assert client.post("/v1/steps/a", content=content).status_code == 200
        assert client.post("/v1/steps/b", content=content).status_code == 503
        monkeypatch.setattr("visionarch.apps.serve.main.IDLE_S", 0.0)
        assert client.post("/v1/steps/b", content=content).status_code == 200
        counts = client.get("/v1/health").json()["counts"]
        assert counts["source_closed{reason=idle}"] == 1
    assert "source a closed (idle)" in caplog.text
    assert "source b closed (shutdown)" in caplog.text


@pytest.mark.integration
def test_a_server_refuses_sinks_that_it_would_not_use(released: Write) -> None:
    with pytest.raises(InvalidInputError, match="no sinks"):
        create_app(released("serve.yaml", run_config(source=None)))


@pytest.mark.integration
def test_server_answers_each_image_and_names_bad_input(released: Write) -> None:
    client = TestClient(create_app(server(released)))
    content = cv2.imencode(".png", red_image())[1].tobytes()
    answers = [client.post("/v1/steps/cam", content=content).json() for _ in range(2)]
    assert [a["seq"] for a in answers] == [0, 1]
    tracks = answers[1]["decision"]["state"]["values"]["red_tracks"]["arrays"]["track_id"]
    assert tracks["data"] == [1]
    assert client.post("/v1/steps/other", content=content).json()["seq"] == 0
    assert client.post("/v1/steps/cam", content=b"text").status_code == 422
    assert client.get("/v1/health").json()["status"] == "ready"


@pytest.mark.integration
def test_ensemble_and_spare_from_configuration(
    released: Write, capsys: pytest.CaptureFixture[str]
) -> None:
    red_video("in.avi")
    models = {"models": ["red@1", "red@1"], "combiners": {"red": {"type": "merge_boxes"}}}
    changes = {
        "predict": {"type": "ensemble", "params": models},
        "spare": {"type": "model", "params": {"model": "red@1"}},
        "timeout_s": 5.0,
    }
    assert main(["run", released("run.yaml", run_config(**changes))]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["new"] == 6


@pytest.mark.integration
def test_failed_limit_is_an_exit_code_and_cannot_be_approved(
    write: Write, without_torch: None
) -> None:
    ingest(write)
    config = write("build.yaml", build_config(bound=1.1))
    main(["build", config])
    answer_labels()
    assert main(["build", config]) == 3
    assert main(["build", "approve", config]) == 2


@pytest.mark.integration
@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"typo": 1}, "typo"),
        ({"fallback": FALLBACK | {"typo": 1}}, "typo"),
        ({"source": {"type": "camera9"}}, "camera9"),
        ({"predict": {"type": "model", "params": {"model": "none@1"}}}, "none@1"),
        ({"analyzers": [{"type": "os:system", "params": {}}]}, "os:system"),
        ({"schema_version": 2}, "schema_version"),
    ],
)
def test_configuration_mistakes_are_named(
    write: Write, capsys: pytest.CaptureFixture[str], changes: dict[str, Any], named: str
) -> None:
    red_video("in.avi")
    assert main(["run", write("run.yaml", run_config(**changes))]) == 2
    assert named in capsys.readouterr().err


@pytest.mark.integration
def test_coco_annotations_become_samples_and_labels(write: Write) -> None:
    cv2.imwrite("7.png", red_image())
    rows = [{"image_id": 1, "category_id": 9, "bbox": [16, 8, 8, 8], "area": 60, "iscrowd": 1}]
    images = [{"id": 1, "file_name": "7.png"}]
    content = {"categories": [{"id": 9}, {"id": 4}], "images": images, "annotations": rows}
    Path("a.json").write_text(json.dumps(content), encoding="utf-8")
    params = {"annotations": "a.json", "images": ".", "head": "red", "origin": "human:x"}
    config = {"output": "data", "license": "open", "importer": {"type": "coco", "params": params}}
    assert main(["ingest", write("ingest.yaml", config)]) == 0
    (label,) = read_document(tuple[Label, ...], Path("data/labels.json"))
    assert label.value.arrays["xyxy_px"].tolist() == [[16, 8, 24, 16]]
    assert (label.value.arrays["class_id"].tolist(), label.value.arrays["crowd"][0]) == ([1], 1)


@pytest.mark.integration
def test_int8_is_calibrated_with_samples_outside_the_test_split(
    write: Write, without_torch: None, capsys: pytest.CaptureFixture[str]
) -> None:
    ingest(write)
    content = build_config()
    content["optimize"] = {"precision": "int8", "format": "onnx"}
    config = write("build.yaml", content)
    main(["build", config])
    answer_labels()
    capsys.readouterr()
    assert main(["build", config]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "wait_approval"

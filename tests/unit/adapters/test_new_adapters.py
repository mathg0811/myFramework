"""Adapters of the target architecture against real libraries and real files."""

import hashlib
import http.client
import io
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.contract_helpers import RUN, artifact
from tests.fake_training import red_box_model
from tests.fakes import camera, one_box

from visionarch.adapters.codecs import GridCodec, YoloxCodec
from visionarch.adapters.combiners import MeanValues, MergeBoxes
from visionarch.adapters.files import (
    FileStore,
    JsonlSink,
    LabelFolder,
    Sinks,
    steps_to_review,
    write_atomic,
    write_document,
)
from visionarch.adapters.iou_tracker import IouTracker
from visionarch.adapters.media import VideoSource, decode_image
from visionarch.adapters.metrics import ClassAccuracy, CocoBoxes, RunMetrics
from visionarch.adapters.onnx_optimizer import OnnxOptimizer
from visionarch.adapters.ort_runtime import OrtRuntime
from visionarch.adapters.registry import ModelRegistry
from visionarch.shared.errors import (
    ContractViolationError,
    DependencyFailureError,
    DependencyTimeoutError,
    DependencyUnavailableError,
    InvalidInputError,
)
from visionarch.shared.types import (
    Case,
    Decision,
    EvaluationReport,
    Event,
    FileRef,
    Head,
    HeadSpec,
    Label,
    Level,
    ModelSpec,
    OptimizePlan,
    Prediction,
    ReviewItem,
    Step,
    StepRecord,
    StepStatus,
    StreamKind,
    StreamSpec,
    Verdict,
)

SPEC = ModelSpec(
    "red",
    "fixed",
    (StreamSpec("image", StreamKind.IMAGE, (48, 64, 3)),),
    (HeadSpec("person", "boxes", ("red",)),),
)


def boxes(*rows: tuple[float, ...]) -> Head:
    values = np.array(rows, np.float64).reshape(-1, 6)
    kinds = values[:, 5].astype(np.int64)
    return Head("boxes", {"xyxy_px": values[:, :4], "score": values[:, 4], "class_id": kinds})


def prediction(head: Head, seq: int = 0) -> Prediction:
    frame = camera("cam", seq)
    return Prediction("m@1", "cam", seq, frame.t, {"person": head})


# --- files ----------------------------------------------------------------------------------
@pytest.mark.unit
def test_store_detects_a_changed_file_and_never_leaves_its_folder(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    file = store.save("a.bin", b"one")
    assert store.load(file) == b"one"
    (tmp_path / "store/a.bin").write_bytes(b"two")
    with pytest.raises(DependencyFailureError):
        store.load(file)
    with pytest.raises(InvalidInputError):
        store.save("../outside", b"")
    with pytest.raises(InvalidInputError):
        store.put(str(tmp_path / "missing.mp4"))


@pytest.mark.unit
def test_store_names_a_copied_file_by_its_content(tmp_path: Path) -> None:
    (tmp_path / "a.MP4").write_bytes(b"video")
    store = FileStore(tmp_path / "store")
    first, second = store.put(str(tmp_path / "a.MP4")), store.put(str(tmp_path / "a.MP4"))
    assert first == second
    assert first.uri.endswith(".mp4")
    assert store.load(first) == b"video"


@pytest.mark.unit
def test_label_folder_waits_for_the_answer(tmp_path: Path) -> None:
    tool, items = LabelFolder(tmp_path), (ReviewItem("s", 3, 1.0),)
    ticket = tool.push(items)
    assert tool.push(items) == ticket
    assert tool.pull(ticket) is None
    write_document(
        tmp_path / ticket / "labels.json", (Label("s", 3, "person", one_box(), "human:a"),)
    )
    answer = tool.pull(ticket)
    assert answer is not None
    assert (answer[0].sample_id, answer[0].value.kind) == ("s", "boxes")
    with pytest.raises(InvalidInputError):
        tool.pull("task-unknown")


@pytest.mark.unit
def test_doubtful_steps_of_a_stored_run_become_candidates(tmp_path: Path) -> None:
    sink = JsonlSink(tmp_path / "run.jsonl")
    flag = Verdict(Level.FLAG, "speed", "person", "too fast")
    steps = (
        Step(camera("cam", 0), StepStatus.NEW, prediction(one_box())),
        Step(camera("cam", 1), StepStatus.NEW, prediction(one_box(), 1), (flag,)),
        Step(camera("cam", 2), StepStatus.MISSING),
    )
    for step in steps:
        sink.write(StepRecord(step, Decision(), None, {}))
    sink.close(())
    sink.close(())
    found = steps_to_review(tmp_path / "run.jsonl")
    assert [(i.seq, i.priority, i.reasons) for i in found] == [
        (1, 0.5, ("speed",)),
        (2, 1.0, ("status:missing",)),
    ]
    assert "closing_events" in json.loads((tmp_path / "run.jsonl").read_text().splitlines()[-1])


@pytest.mark.unit
def test_every_sink_is_closed_even_if_one_fails(tmp_path: Path) -> None:
    class Broken:
        def write(self, record: StepRecord) -> None:
            """Accept."""

        def close(self, events: tuple[Event, ...]) -> None:
            raise DependencyFailureError("disk full")

    good = JsonlSink(tmp_path / "a.jsonl")
    with pytest.raises(DependencyFailureError):
        Sinks((Broken(), good)).close(())
    assert "closing_events" in (tmp_path / "a.jsonl").read_text()


@pytest.mark.unit
def test_registry_numbers_releases_and_keeps_one_per_artifact(tmp_path: Path) -> None:
    registry, model = ModelRegistry(tmp_path), artifact("det", HeadSpec("person", "boxes"))
    report = EvaluationReport("det@1", "d@1", {}, {}, RUN)
    registry.release(model, report)
    registry.release(model, report)
    registry.release(replace(model, version="2"), report)
    assert registry.get("det@1") == model
    assert registry.get("det@2").version == "2"
    for wrong in ("det@3", "det", "other@1"):
        with pytest.raises(InvalidInputError):
            registry.get(wrong)


# --- video ----------------------------------------------------------------------------------
@pytest.mark.unit
def test_video_source_keeps_order_time_and_colour(video_path: str) -> None:
    source = VideoSource(video_path)
    frames = list(iter(source.read, None))
    source.close()
    source.close()
    assert [f.seq for f in frames] == list(range(12))
    assert frames[1].t.t_ns == 40_000_000
    assert np.asarray(frames[0].streams["image"].data).shape == (48, 64, 3)


@pytest.mark.unit
def test_video_source_names_unusable_files(tmp_path: Path) -> None:
    (tmp_path / "x.mp4").write_bytes(b"no video")
    with pytest.raises(InvalidInputError):
        VideoSource(tmp_path / "x.mp4")
    with pytest.raises(InvalidInputError):
        decode_image(b"no image")


@pytest.mark.unit
def test_late_frames_are_skipped_in_real_time(
    make_video: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, now = VideoSource(make_video(fps=25.0), realtime=True), [1.0]
    monkeypatch.setattr("visionarch.adapters.media.time.monotonic", lambda: now[0])
    first = source.read()
    now[0] += 0.13  # three frames later
    second = source.read()
    assert first is not None and second is not None
    assert (first.seq, second.seq, source.skipped) == (0, 3, 2)
    assert second.t.t_ns == 120_000_000


# --- runtime and codecs ----------------------------------------------------------------------
def red_file(tmp_path: Path) -> FileStore:
    store = FileStore(tmp_path)
    store.save("red.onnx", red_box_model(SPEC))
    return store


@pytest.mark.unit
def test_runtime_and_grid_codec_find_a_red_cell_in_image_pixels(tmp_path: Path) -> None:
    red_file(tmp_path)
    image = np.zeros((96, 128, 3), np.uint8)
    image[32:48, 64:80] = (255, 0, 0)  # one cell of the half-size model input
    frame = camera("cam", 0)
    frame = replace(frame, streams={"image": replace(frame.streams["image"], data=image)})
    codec, runtime = GridCodec(SPEC, score=0.9), OrtRuntime(tmp_path / "red.onnx")
    tensors, context = codec.encode((frame, camera("cam", 1)))
    first, second = codec.decode(runtime.run(tensors, None), context)
    np.testing.assert_allclose(first["person"].arrays["xyxy_px"], [[64, 32, 80, 48]])
    assert len(second["person"].arrays["score"]) == 0


@pytest.mark.unit
def test_runtime_reports_time_limit_wrong_device_and_wrong_precision(tmp_path: Path) -> None:
    red_file(tmp_path)
    path = tmp_path / "red.onnx"
    big = {"images": np.zeros((512, 3, 48, 64), np.float32)}
    with pytest.raises(DependencyTimeoutError):
        OrtRuntime(path).run(big, 1e-6)
    with pytest.raises(DependencyFailureError):
        OrtRuntime(path).run({"images": np.zeros((1, 3, 5), np.float32)}, None)
    with pytest.raises(DependencyUnavailableError):
        OrtRuntime(path, device="cuda")
    with pytest.raises(ContractViolationError):
        OrtRuntime(path, precision="fp16")
    with pytest.raises(DependencyUnavailableError):
        OrtRuntime(tmp_path / "missing.onnx")


@pytest.mark.unit
def test_runtime_notices_a_late_result_when_its_timer_does_not_fire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    red_file(tmp_path)
    runtime = OrtRuntime(tmp_path / "red.onnx")
    monkeypatch.setattr("threading.Timer.start", lambda self: None)
    with pytest.raises(DependencyTimeoutError):
        runtime.run({"images": np.zeros((512, 3, 48, 64), np.float32)}, 1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("precision", ["fp16", "int8"])
def test_optimized_files_keep_the_result(tmp_path: Path, precision: str) -> None:
    store = red_file(tmp_path)
    model = replace(
        artifact("red", *SPEC.heads),
        spec=SPEC,
        files=(store.save("red.onnx", red_box_model(SPEC)),),
    )
    frames = tuple(camera("cam", i, level=40 * i) for i in range(4))
    plan = OptimizePlan(precision, "onnx")
    (file,) = OnnxOptimizer(store, GridCodec).optimize(model, plan, frames)
    runtime = OrtRuntime(store.path(file), precision=precision)
    tensors, _ = GridCodec(SPEC).encode(frames)
    wanted = OrtRuntime(tmp_path / "red.onnx").run(tensors, None)["person"]
    np.testing.assert_allclose(runtime.run(tensors, None)["person"], wanted, atol=0.02)


@pytest.mark.unit
def test_yolox_codec_decodes_its_grid() -> None:
    spec = replace(
        SPEC,
        inputs=(StreamSpec("image", StreamKind.IMAGE, (32, 64, 3)),),
        heads=(HeadSpec("person", "boxes", ("a", "b")),),
    )
    raw = np.zeros((1, 32 + 8 + 2, 7), np.float32)
    raw[0, 8 + 3] = (0.5, 0.5, np.log(2), np.log(1), 0.8, 0.1, 0.9)  # stride 8, row 1, column 3
    codec = YoloxCodec(spec, score=0.5)
    tensors, context = codec.encode((camera("cam", 0, level=7),))
    assert tensors["images"].shape == (1, 3, 32, 64)
    assert tensors["images"].max() == 114  # padding; the image itself keeps 0-255 values
    ((name, head),) = codec.decode({"output": raw}, context)[0].items()
    assert (name, head.arrays["class_id"].tolist()) == ("person", [1])
    scale = 32 / 48
    np.testing.assert_allclose(
        head.arrays["xyxy_px"], [[20 / scale, 8 / scale, 36 / scale, 16 / scale]], rtol=1e-5
    )
    np.testing.assert_allclose(head.arrays["score"], [0.72], rtol=1e-5)
    with pytest.raises(ContractViolationError):
        codec.decode({"output": raw[:, :-1]}, context)


# --- combining, tracking, measuring ----------------------------------------------------------
@pytest.mark.unit
def test_boxes_of_two_models_merge_and_a_lonely_box_loses_score() -> None:
    one = boxes((0, 0, 10, 10, 0.8, 0), (50, 50, 60, 60, 0.6, 0))
    two = boxes((0, 0, 10, 12, 0.8, 0), (0, 0, 10, 10, 0.4, 1))
    merged = MergeBoxes().combine((one, two))
    np.testing.assert_allclose(merged.arrays["score"], [0.8, 0.3, 0.2])
    np.testing.assert_allclose(merged.arrays["xyxy_px"][0], [0, 0, 10, 11])
    assert merged.uncertainty is not None
    np.testing.assert_allclose(merged.uncertainty.values, [0, 0.5, 0.5])
    assert len(MergeBoxes().combine((boxes(), boxes())).arrays["score"]) == 0


@pytest.mark.unit
def test_mean_values_states_the_disagreement() -> None:
    heads = tuple(Head("vector", {"values": np.array([v])}) for v in (1.0, 3.0))
    merged = MeanValues().combine(heads)
    assert merged.arrays["values"].tolist() == [2.0]
    assert merged.uncertainty is not None
    assert merged.uncertainty.values.tolist() == [1.0]


@pytest.mark.unit
def test_tracks_keep_their_number_and_end_with_times() -> None:
    tracker = IouTracker("person", max_gap_s=0.05)
    memory, ids = tracker.start(), []
    events: list[Event] = []
    path = [[(0, 0, 10, 10, 1, 0)], [(2, 0, 12, 10, 1, 0), (50, 0, 60, 10, 1, 0)], [], [], []]
    for seq, rows in enumerate(path):
        head = boxes(*rows)
        step = Step(camera("cam", seq), StepStatus.NEW, prediction(head, seq))
        memory, given, found = tracker.update(step, {"person": head}, memory)
        ids.append(given["person_tracks"].arrays["track_id"].tolist())
        events += found
    assert ids == [[1], [1, 2], [], [], []]
    assert [(e.subject, round(e.values["duration_s"], 3)) for e in events] == [
        ("person:1", 0.033),
        ("person:2", 0.0),
    ]
    assert tracker.finish(memory) == ()


@pytest.mark.unit
def test_coco_metric_matches_hand_made_cases() -> None:
    truth = {"person": boxes((0, 0, 10, 10, 1, 0))}
    perfect = Case(prediction(boxes((0, 0, 10, 10, 0.9, 0))), truth)
    missed = Case(None, truth)
    metric = CocoBoxes("person")
    assert metric.compute((perfect,))["person/ap"] == pytest.approx(1.0)
    assert metric.compute((missed,)) == {
        "person/ap": 0.0,
        "person/ap50": 0.0,
        "person/recall": 0.0,
    }
    assert metric.compute((perfect, missed))["person/recall"] == pytest.approx(0.5)
    assert metric.compute((Case(None, {}),)) == {}


@pytest.mark.unit
def test_class_accuracy_counts_missed_steps_as_wrong() -> None:
    day = Head("classes", {"score": np.array([[0.9, 0.1]])})
    good = Case(replace(prediction(one_box()), heads={"light": day}), {"light": day})
    assert ClassAccuracy("light").compute((good, Case(None, {"light": day}))) == {
        "light/accuracy": 0.5
    }


@pytest.mark.unit
def test_run_metrics_summarize() -> None:
    metrics = RunMetrics()
    metrics.count("verdict", {"rule": "speed", "level": "flag"})
    metrics.time("total", 0.002)
    assert metrics.summary() == {
        "counts": {"verdict{level=flag,rule=speed}": 1},
        "seconds": {"total": {"p50_ms": 2.0, "p99_ms": 2.0}},
    }


class Answer(io.BytesIO):
    """What ``urlopen`` returns."""


@pytest.mark.unit
def test_a_bad_download_is_not_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good, answers = b"model", [b"half", b"model"]
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: Answer(answers.pop(0)))
    file = FileRef("https://host/a%20b.onnx?token=x/y", hashlib.sha256(good).hexdigest(), 5)
    store = FileStore(tmp_path)
    with pytest.raises(DependencyFailureError):
        store.path(file)
    assert not list(tmp_path.iterdir())
    assert store.load(file) == good
    assert store.path(file).name.endswith("-a b.onnx")
    assert not answers


@pytest.mark.unit
def test_a_damaged_copy_of_a_remote_file_is_fetched_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: Answer(b"model"))
    file = FileRef("https://host/m.onnx", hashlib.sha256(b"model").hexdigest(), 5)
    store = FileStore(tmp_path)
    store.path(file).write_bytes(b"damaged")
    assert store.load(file) == b"model"


@pytest.mark.unit
def test_a_broken_connection_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object, **__: object) -> None:
        raise http.client.IncompleteRead(b"")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(DependencyUnavailableError):
        FileStore(tmp_path).path(FileRef("https://host/m.onnx", "0" * 64, 5))


@pytest.mark.unit
def test_two_writers_of_one_file_do_not_share_a_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[Path] = []
    write = Path.write_bytes

    def note(path: Path, content: bytes) -> int:
        used.append(path)
        return write(path, content)

    monkeypatch.setattr(Path, "write_bytes", note)
    write_atomic(tmp_path / "a", b"1")
    write_atomic(tmp_path / "a", b"2")
    assert used[0] != used[1]
    assert [path.name for path in tmp_path.iterdir()] == ["a"]


@pytest.mark.unit
def test_registry_ignores_files_that_are_no_release(tmp_path: Path) -> None:
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "notes.json").write_text("{}")
    with pytest.raises(InvalidInputError):
        ModelRegistry(tmp_path).get("m@1")


@pytest.mark.unit
def test_optimizer_converts_errors_of_its_libraries(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    model = replace(
        artifact("red", *SPEC.heads), spec=SPEC, files=(store.save("red.onnx", b"no model"),)
    )
    optimizer = OnnxOptimizer(store, GridCodec)
    for precision in ("fp16", "int8"):
        with pytest.raises(DependencyFailureError):
            optimizer.optimize(model, OptimizePlan(precision, "onnx"), (camera("cam", 0),))


@pytest.mark.unit
def test_foreign_context_and_memory_break_the_contract() -> None:
    with pytest.raises(ContractViolationError):
        GridCodec(SPEC).decode({}, None)
    with pytest.raises(ContractViolationError):
        IouTracker("person").finish(None)


@pytest.mark.unit
def test_no_time_left_is_a_timeout(tmp_path: Path) -> None:
    red_file(tmp_path)
    with pytest.raises(DependencyTimeoutError):
        OrtRuntime(tmp_path / "red.onnx").run({}, 0.0)


@pytest.mark.unit
def test_run_metrics_count_every_call_of_several_threads() -> None:
    metrics = RunMetrics()

    def work(number: int) -> None:
        for step in range(500):
            metrics.count("steps", {})
            metrics.time(f"{number}-{step}", 0.1)
            if step % 100 == 0:
                metrics.summary()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    assert metrics.counts == {"steps": 4000}
    assert len(metrics.seconds) == 4000

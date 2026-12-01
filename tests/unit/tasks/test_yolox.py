from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from visionarch.core import (
    TASK_MODELS,
    BackendCapabilities,
    BackendConfig,
    ConfigError,
    Device,
    NumericalInstability,
    Precision,
    TensorLike,
    TensorSpec,
)
from visionarch.tasks.detection.coco import COCO80, PERSON, SPORTS_BALL
from visionarch.tasks.detection.yolox import YoloxDetector, decode_yolox, yolox_grids
from visionarch.testing import image_observation

SIZE = 64
GRIDS = yolox_grids(SIZE, SIZE)
ANCHORS = len(GRIDS)  # 8x8 + 4x4 + 2x2


def _raw(
    cells: Sequence[tuple[int, float, float, float, float, float, int]], classes: int = 80
) -> np.ndarray:
    """(anchor, dx, dy, log_w, log_h, objectness, class) rows; everything else empty."""
    raw = np.zeros((ANCHORS, 5 + classes), np.float32)
    raw[:, 2:4] = -10.0  # tiny boxes for empty anchors
    for anchor, dx, dy, lw, lh, obj, cls in cells:
        raw[anchor, :5] = [dx, dy, lw, lh, obj]
        raw[anchor, 5 + cls] = 1.0
    return raw


class StubBackend:
    capabilities = BackendCapabilities(
        devices=frozenset({Device.CPU}),
        precisions=frozenset({Precision.FP32}),
        dynamic_shapes=False,
    )

    def __init__(
        self,
        raw: np.ndarray,
        *,
        size: int = SIZE,
        anchors: int = ANCHORS,
        outputs: int = 1,
        dtype: type = np.float32,
    ) -> None:
        self.raw: np.ndarray = raw.astype(dtype)
        self.input_specs = [TensorSpec("images", (1, 3, size, size), dtype)]
        self.output_specs = [
            TensorSpec(f"out{i}", (1, anchors, raw.shape[-1]), dtype) for i in range(outputs)
        ]
        self.seen: list[np.ndarray] = []

    def load(self, config: BackendConfig) -> None: ...

    def infer(self, inputs: Mapping[str, TensorLike]) -> dict[str, TensorLike]:
        self.seen.append(inputs["images"])
        return {"out0": self.raw[None]}

    def warmup(self, iterations: int = 3) -> None: ...

    def close(self) -> None: ...


def test_grid_order_matches_the_export() -> None:
    assert ANCHORS == 64 + 16 + 4
    np.testing.assert_array_equal(GRIDS[0], [0, 0, 8])
    np.testing.assert_array_equal(GRIDS[1], [1, 0, 8])  # x varies fastest
    np.testing.assert_array_equal(GRIDS[8], [0, 1, 8])
    np.testing.assert_array_equal(GRIDS[64], [0, 0, 16])
    assert len(yolox_grids(416, 416)) == 3549 and len(yolox_grids(640, 640)) == 8400


def test_decode_one_anchor() -> None:
    anchor = 3 * 8 + 2  # stride 8, cell (x=2, y=3)
    boxes, scores, classes = decode_yolox(
        _raw([(anchor, 0.5, 0.5, np.log(2), np.log(4), 0.8, 7)]), GRIDS
    )
    np.testing.assert_allclose(boxes[anchor], [12, 12, 28, 44], atol=1e-4)
    assert scores[anchor] == pytest.approx(0.8)
    assert classes[anchor] == 7


def test_detector_end_to_end_with_geometry() -> None:
    a, b, c = 3 * 8 + 2, 3 * 8 + 3, 64 + 5  # two overlapping persons + one ball (stride 16)
    raw = _raw([
        (a, 0.5, 0.5, np.log(2), np.log(4), 0.9, PERSON),
        (b, -0.4, 0.5, np.log(2), np.log(4), 0.6, PERSON),  # near-duplicate → NMS
        (c, 0.5, 0.5, 0.0, 0.0, 0.7, SPORTS_BALL),
        (0, 0.0, 0.0, 0.0, 0.0, 0.1, PERSON),  # below the score threshold
    ])  # fmt: skip
    backend = StubBackend(raw)
    detector = YoloxDetector(backend, score_threshold=0.25)
    # 128 x 96 frame → scale 0.5, content top-left, no padding offset
    [prediction] = detector.predict([image_observation(0, height=96, width=128)])
    result = prediction["detections"]
    assert sorted(result.class_ids.tolist()) == [PERSON, SPORTS_BALL]  # type: ignore[attr-defined]
    person = result.boxes[result.class_ids == PERSON][0]  # type: ignore[attr-defined]
    np.testing.assert_allclose(person, [24, 24, 56, 88], atol=1e-3)
    assert result.labels[PERSON] == "person"  # type: ignore[attr-defined]
    tensor = backend.seen[0]
    assert tensor.shape == (1, 3, SIZE, SIZE) and tensor.max() > 1.0  # raw 0-255 values
    assert tensor[0, :, -1, -1].tolist() == [114.0] * 3  # bottom-right padding
    persons_only = YoloxDetector(StubBackend(raw), classes=[PERSON])
    [only] = persons_only.predict([image_observation(0)])
    assert set(only["detections"].class_ids.tolist()) == {PERSON}  # type: ignore[attr-defined]
    capped = YoloxDetector(StubBackend(raw), max_detections=1)
    assert len(capped.predict([image_observation(0)])[0]["detections"]) == 1  # type: ignore[arg-type]


def test_fp16_models_get_fp16_inputs_and_float32_results() -> None:
    raw = _raw([(3 * 8 + 2, 0.5, 0.5, np.log(2), np.log(4), 0.9, PERSON)])
    fp32 = YoloxDetector(StubBackend(raw)).predict([image_observation(0)])[0]["detections"]
    backend = StubBackend(raw, dtype=np.float16)
    fp16 = YoloxDetector(backend).predict([image_observation(0)])[0]["detections"]
    assert backend.seen[0].dtype == np.float16
    assert YoloxDetector(backend).model_id == "yolox-64x64-fp16"
    assert fp16.boxes.dtype == np.float32  # type: ignore[attr-defined]
    np.testing.assert_allclose(fp16.boxes, fp32.boxes, atol=0.05)  # type: ignore[attr-defined]


def test_labels_only_for_coco_heads() -> None:
    raw = _raw([], classes=3)
    detector = YoloxDetector(StubBackend(raw))
    assert detector.predict([image_observation(0)])[0]["detections"].labels == {}  # type: ignore[attr-defined]
    assert len(COCO80) == 80


def test_numeric_failure() -> None:
    raw = _raw([])
    raw[0, 0] = np.nan
    with pytest.raises(NumericalInstability):
        YoloxDetector(StubBackend(raw)).predict([image_observation(0)])


@pytest.mark.parametrize(
    ("backend", "kwargs", "message"),
    [
        (lambda: StubBackend(_raw([]), outputs=2), {}, "one input and one output"),
        (lambda: StubBackend(_raw([]), anchors=10), {}, "anchors expected"),
        (lambda: StubBackend(_raw([])), {"score_threshold": 2.0}, "invalid"),
        (lambda: StubBackend(_raw([])), {"max_detections": 0}, "invalid"),
    ],
)
def test_configuration_errors(backend, kwargs, message) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ConfigError, match=message):
        YoloxDetector(backend(), **kwargs)


def test_static_size_required() -> None:
    stub = StubBackend(_raw([]))
    stub.input_specs = [TensorSpec("images", (1, 3, -1, -1), np.float32)]
    with pytest.raises(ConfigError, match="static size"):
        YoloxDetector(stub)


def test_registered() -> None:
    assert TASK_MODELS.get("yolox") is YoloxDetector


@pytest.mark.model
def test_real_model_when_fetched() -> None:
    from visionarch.runtime.model_store import resolve_model_uri

    try:
        resolve_model_uri("models://yolox-nano")
    except ConfigError:
        pytest.skip("yolox-nano not fetched (uv run visionarch models fetch yolox-nano)")
    from visionarch.runtime.onnxruntime_backend import OnnxRuntimeBackend

    backend = OnnxRuntimeBackend()
    backend.load(BackendConfig(model_uri="models://yolox-nano"))
    detector = YoloxDetector(backend)
    assert detector.model_id == "yolox-416x416"
    [prediction] = detector.predict([image_observation(0, height=360, width=640)])
    assert prediction["detections"].kind == "detections"


@pytest.mark.model
def test_real_fp16_model_matches_fp32_when_fetched() -> None:
    from visionarch.core import Precision
    from visionarch.runtime.model_store import resolve_model_uri
    from visionarch.runtime.onnxruntime_backend import OnnxRuntimeBackend

    try:
        resolve_model_uri("models://yolox-nano")
        resolve_model_uri("models://yolox-nano-fp16")
    except ConfigError:
        pytest.skip(
            "yolox-nano(-fp16) not fetched (uv run visionarch models fetch yolox-nano-fp16)"
        )
    observation = image_observation(0, height=360, width=640)
    results = []
    for uri, precision in (("yolox-nano", Precision.FP32), ("yolox-nano-fp16", Precision.FP16)):
        backend = OnnxRuntimeBackend()
        backend.load(BackendConfig(model_uri=f"models://{uri}", precision=precision))
        [prediction] = YoloxDetector(backend).predict([observation])
        results.append(prediction["detections"])
    fp32, fp16 = results
    assert len(fp16) == len(fp32)  # type: ignore[arg-type]
    if len(fp32):  # type: ignore[arg-type]
        np.testing.assert_allclose(fp16.boxes, fp32.boxes, atol=2.0)  # type: ignore[attr-defined]

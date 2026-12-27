"""YOLOX on fetched model files (skips when they are missing; see ``docs/ENVIRONMENT.md``)."""

from __future__ import annotations

import numpy as np
import pytest

from visionarch.apps.testing import image_observation
from visionarch.modules.tasks.detection.yolox import YoloxDetector
from visionarch.shared.core import BackendConfig, ConfigError, Precision

pytestmark = [pytest.mark.hil, pytest.mark.model]


def test_real_model_when_fetched() -> None:
    from visionarch.adapters.runtime.model_store import resolve_model_uri

    try:
        resolve_model_uri("models://yolox-nano")
    except ConfigError:
        pytest.skip("yolox-nano not fetched (uv run visionarch models fetch yolox-nano)")
    from visionarch.adapters.runtime.onnxruntime_backend import OnnxRuntimeBackend

    backend = OnnxRuntimeBackend()
    backend.load(BackendConfig(model_uri="models://yolox-nano"))
    detector = YoloxDetector(backend)
    assert detector.model_id == "yolox-416x416"
    [prediction] = detector.predict([image_observation(0, height=360, width=640)])
    assert prediction["detections"].kind == "detections"


def test_real_fp16_model_matches_fp32_when_fetched() -> None:
    from visionarch.adapters.runtime.model_store import resolve_model_uri
    from visionarch.adapters.runtime.onnxruntime_backend import OnnxRuntimeBackend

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

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")

from visionarch.core import (  # noqa: E402
    BACKENDS,
    BackendConfig,
    BackendUnavailable,
    ConfigError,
    ContractViolation,
    Device,
    InferenceError,
    Precision,
)
from visionarch.runtime import onnxruntime_backend as module  # noqa: E402
from visionarch.runtime.model_store import resolve_model_uri  # noqa: E402
from visionarch.runtime.onnxruntime_backend import OnnxRuntimeBackend  # noqa: E402
from visionarch.telemetry.memory import InMemoryMetrics  # noqa: E402


def _loaded(path: str, **config: Any) -> OnnxRuntimeBackend:
    backend = OnnxRuntimeBackend()
    backend.load(BackendConfig(model_uri=path, **config))
    return backend


def test_registered() -> None:
    assert BACKENDS.get("onnxruntime") is OnnxRuntimeBackend


def test_specs_come_from_the_model(make_onnx: Callable[..., str]) -> None:
    backend = _loaded(make_onnx())
    [x] = backend.input_specs
    assert (x.name, x.shape, x.dtype) == ("x", (-1, 4), np.dtype(np.float32))
    assert {s.name: s.shape for s in backend.output_specs} == {"y": (-1, 4), "shape": (2,)}
    assert backend.active_providers == ["CPUExecutionProvider"]


def test_inference_and_metrics(make_onnx: Callable[..., str]) -> None:
    metrics = InMemoryMetrics()
    backend = OnnxRuntimeBackend(metrics=metrics)
    backend.load(BackendConfig(model_uri=Path(make_onnx()).as_uri()))
    out = backend.infer({"x": np.array([[-1, 2, -3, 4]], np.float32)})
    np.testing.assert_array_equal(out["y"], [[0, 2, 0, 4]])
    np.testing.assert_array_equal(out["shape"], [1, 4])
    assert len(metrics.values("backend.infer.latency_s")) == 1


def test_fp16_models(make_onnx: Callable[..., str]) -> None:
    fp16 = _loaded(make_onnx("float16"), precision=Precision.FP16)
    out = fp16.infer({"x": np.ones((2, 4), np.float16)})
    assert out["y"].dtype == np.float16
    with pytest.raises(BackendUnavailable, match="not an FP16 model"):
        _loaded(make_onnx(), precision=Precision.FP16)
    with pytest.raises(BackendUnavailable, match="does not support int8"):
        _loaded(make_onnx(), precision=Precision.INT8)


def test_missing_or_invalid_model(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        resolve_model_uri(str(tmp_path / "missing.onnx"))
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    with pytest.raises(ConfigError, match="cannot load"):
        _loaded(str(broken))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"threads": 2}, "unknown onnxruntime options"),
        ({"intra_op_num_threads": -1}, "non-negative integer"),
        ({"graph_optimization_level": "max"}, "graph_optimization_level"),
    ],
)
def test_invalid_options(
    make_onnx: Callable[..., str], options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        _loaded(make_onnx(), options=options)


def test_valid_options(make_onnx: Callable[..., str]) -> None:
    options = {
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "graph_optimization_level": "basic",
    }
    assert _loaded(make_onnx(), options=options).input_specs


@pytest.mark.skipif(
    "CUDAExecutionProvider" in ort.get_available_providers(), reason="CPU-only build expected"
)
def test_cuda_requested_on_a_cpu_build(make_onnx: Callable[..., str]) -> None:
    with pytest.raises(BackendUnavailable, match="not available in this onnxruntime build"):
        _loaded(make_onnx(), device=Device.CUDA)


def test_silent_cpu_fallback_is_refused(
    make_onnx: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Risk R1: CUDA is 'available' but the session ends up on CPU only."""
    real = ort.InferenceSession

    class CpuOnlySession(real):  # type: ignore[misc, valid-type]
        def __init__(self, path: str, sess_options: Any = None, providers: Any = None) -> None:
            super().__init__(path, sess_options=sess_options, providers=["CPUExecutionProvider"])

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", CpuOnlySession)
    with pytest.raises(BackendUnavailable, match="refusing to fall back silently"):
        _loaded(make_onnx(), device=Device.CUDA)


def test_lifecycle_and_errors(
    make_onnx: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = OnnxRuntimeBackend()
    with pytest.raises(InferenceError, match="before load"):
        backend.infer({"x": np.zeros((1, 4), np.float32)})
    backend.load(BackendConfig(model_uri=make_onnx()))
    backend.warmup(2)
    with pytest.raises(ContractViolation):
        backend.infer({"z": np.zeros((1, 4), np.float32)})

    def explode(*_: Any) -> Any:
        raise RuntimeError("device lost")

    monkeypatch.setattr(backend._session, "run", explode)
    with pytest.raises(InferenceError, match="device lost"):
        backend.infer({"x": np.zeros((1, 4), np.float32)})
    backend.close()
    assert backend.active_providers == []
    with pytest.raises(InferenceError, match="closed"):
        backend.infer({"x": np.zeros((1, 4), np.float32)})


def test_unsupported_tensor_type() -> None:
    with pytest.raises(ConfigError, match="unsupported type"):
        module._spec(SimpleNamespace(name="s", type="tensor(string)", shape=[1]))

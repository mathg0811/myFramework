"""Shared contract suite for every ``InferenceBackend`` implementation (`docs/ARCHITECTURE.md` §6).

A new backend joins by adding a factory to ``BACKEND_FACTORIES``. GPU-only backends mark their
factory with ``pytest.mark.gpu`` so they run on the self-hosted runner only.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from visionarch.core import (
    BackendConfig,
    BackendUnavailable,
    ContractViolation,
    Device,
    InferenceBackend,
    InferenceError,
    Precision,
    TensorSpec,
)
from visionarch.runtime.fake import FakeBackend

INPUTS = (TensorSpec("images", (-1, 3, 32, 32), np.float32),)
OUTPUTS = (
    TensorSpec("boxes", (-1, 10, 4), np.float32),
    TensorSpec("labels", (-1, 10), np.int64),
)


BackendFactory = Callable[[Callable[..., str]], tuple[InferenceBackend, BackendConfig]]


def _fake(_: Callable[..., str]) -> tuple[InferenceBackend, BackendConfig]:
    return FakeBackend(INPUTS, OUTPUTS), BackendConfig(model_uri="inline://explicit-specs")


def _fake_detector_preset(_: Callable[..., str]) -> tuple[InferenceBackend, BackendConfig]:
    return FakeBackend(), BackendConfig(model_uri="fake://detector")


def _onnxruntime(make_onnx: Callable[..., str]) -> tuple[InferenceBackend, BackendConfig]:
    pytest.importorskip("onnxruntime")
    from visionarch.runtime.onnxruntime_backend import OnnxRuntimeBackend

    return OnnxRuntimeBackend(), BackendConfig(model_uri=make_onnx())


def _onnxruntime_cuda(make_onnx: Callable[..., str]) -> tuple[InferenceBackend, BackendConfig]:
    pytest.importorskip("onnxruntime")
    from visionarch.runtime.onnxruntime_backend import OnnxRuntimeBackend

    return OnnxRuntimeBackend(), BackendConfig(model_uri=make_onnx(), device=Device.CUDA)


BACKEND_FACTORIES: dict[str, BackendFactory] = {
    "fake": _fake,
    "fake-detector-preset": _fake_detector_preset,
    "onnxruntime-cpu": _onnxruntime,
}
GPU_BACKEND_FACTORIES: dict[str, BackendFactory] = {"onnxruntime-cuda": _onnxruntime_cuda}
ALL = [
    *(pytest.param(n, id=n) for n in sorted(BACKEND_FACTORIES)),
    *(pytest.param(n, id=n, marks=pytest.mark.gpu) for n in sorted(GPU_BACKEND_FACTORIES)),
]


def _factory(name: str) -> BackendFactory:
    return {**BACKEND_FACTORIES, **GPU_BACKEND_FACTORIES}[name]


@pytest.fixture(params=ALL)
def loaded(request: pytest.FixtureRequest, make_onnx: Callable[..., str]) -> InferenceBackend:
    backend, config = _factory(request.param)(make_onnx)
    backend.load(config)
    return backend


def _inputs(backend: InferenceBackend, batch: int = 2, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        spec.name: rng.random(tuple(batch if d == -1 else d for d in spec.shape)).astype(spec.dtype)
        for spec in backend.input_specs
    }


def test_outputs_match_output_specs(loaded: InferenceBackend) -> None:
    outputs = loaded.infer(_inputs(loaded))
    assert set(outputs) == {spec.name for spec in loaded.output_specs}
    for spec in loaded.output_specs:
        spec.check(outputs[spec.name])


def test_identical_inputs_give_identical_outputs(loaded: InferenceBackend) -> None:
    inputs = _inputs(loaded)
    first, second = loaded.infer(inputs), loaded.infer(inputs)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])


def test_dynamic_batch_axis(loaded: InferenceBackend) -> None:
    if not loaded.capabilities.dynamic_shapes:
        pytest.skip("backend has static shapes")
    outputs = loaded.infer(_inputs(loaded, batch=3))
    batched = [spec.name for spec in loaded.output_specs if spec.shape and spec.shape[0] == -1]
    assert batched, "a dynamic-shape backend should have at least one batched output"
    assert all(outputs[name].shape[0] == 3 for name in batched)


def test_input_contract_is_enforced(loaded: InferenceBackend) -> None:
    good = _inputs(loaded)
    with pytest.raises(ContractViolation):
        loaded.infer({})
    name = loaded.input_specs[0].name
    with pytest.raises(ContractViolation):
        loaded.infer({**good, name: good[name].astype(np.float64)})
    with pytest.raises(ContractViolation):
        loaded.infer({**good, name: good[name][0]})


def test_warmup_is_harmless(loaded: InferenceBackend) -> None:
    inputs = _inputs(loaded)
    before = loaded.infer(inputs)
    loaded.warmup(2)
    after = loaded.infer(inputs)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])


def test_infer_after_close_fails(loaded: InferenceBackend) -> None:
    loaded.close()
    with pytest.raises(InferenceError):
        loaded.infer(_inputs(loaded))


@pytest.mark.parametrize("name", sorted(BACKEND_FACTORIES))
def test_unsupported_device_is_never_silent(name: str, make_onnx: Callable[..., str]) -> None:
    backend, config = BACKEND_FACTORIES[name](make_onnx)
    for device in Device:
        if device not in backend.capabilities.devices:
            with pytest.raises(BackendUnavailable):
                backend.load(BackendConfig(model_uri=config.model_uri, device=device))
    for precision in Precision:
        if precision not in backend.capabilities.precisions:
            with pytest.raises(BackendUnavailable):
                backend.load(BackendConfig(model_uri=config.model_uri, precision=precision))

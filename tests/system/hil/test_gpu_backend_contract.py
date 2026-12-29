"""The shared backend contract suite on backends that need an NVIDIA GPU (self-hosted runner)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from tests.contracts.test_backend_contract import (  # noqa: F401 - collected here with this `loaded`
    BackendFactory,
    test_dynamic_batch_axis,
    test_identical_inputs_give_identical_outputs,
    test_infer_after_close_fails,
    test_input_contract_is_enforced,
    test_outputs_match_output_specs,
    test_warmup_is_harmless,
)

from visionarch.shared.core import BackendConfig, Device, InferenceBackend

pytestmark = [pytest.mark.hil, pytest.mark.gpu]


def _onnxruntime_cuda(make_onnx: Callable[..., str]) -> tuple[InferenceBackend, BackendConfig]:
    from visionarch.adapters.runtime.onnxruntime_backend import OnnxRuntimeBackend

    return OnnxRuntimeBackend(), BackendConfig(model_uri=make_onnx(), device=Device.CUDA)


GPU_BACKEND_FACTORIES: dict[str, BackendFactory] = {"onnxruntime-cuda": _onnxruntime_cuda}


@pytest.fixture(params=sorted(GPU_BACKEND_FACTORIES))
def loaded(request: pytest.FixtureRequest, make_onnx: Callable[..., str]) -> InferenceBackend:
    backend, config = GPU_BACKEND_FACTORIES[request.param](make_onnx)
    backend.load(config)
    return backend

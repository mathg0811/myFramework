from __future__ import annotations

import numpy as np
import pytest

from visionarch.adapters.runtime.fake import FakeBackend, FaultPlan
from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.shared.core import (
    BACKENDS,
    BackendConfig,
    ContractViolation,
    InferenceError,
    TensorSpec,
)

pytestmark = pytest.mark.unit

INPUTS = (TensorSpec("x", (-1, 4), np.float32),)
OUTPUTS = (TensorSpec("y", (-1, 2), np.float32), TensorSpec("ids", (3,), np.int32))
CONFIG = BackendConfig(model_uri="inline://explicit-specs")


def _x(batch: int = 2) -> dict[str, np.ndarray]:
    return {"x": np.ones((batch, 4), np.float32)}


def test_registered_as_fake() -> None:
    assert BACKENDS.get("fake") is FakeBackend


def test_needs_specs() -> None:
    with pytest.raises(ContractViolation):
        FakeBackend((), OUTPUTS)


def test_infer_before_load_fails() -> None:
    with pytest.raises(InferenceError, match="before load"):
        FakeBackend(INPUTS, OUTPUTS).infer(_x())


def test_static_and_integer_outputs() -> None:
    backend = FakeBackend(INPUTS, OUTPUTS)
    backend.load(CONFIG)
    out = backend.infer(_x(5))
    assert out["y"].shape == (5, 2)
    assert out["ids"].shape == (3,)
    assert out["ids"].dtype == np.int32


def test_different_inputs_give_different_outputs() -> None:
    backend = FakeBackend(INPUTS, OUTPUTS)
    backend.load(CONFIG)
    a = backend.infer({"x": np.zeros((1, 4), np.float32)})["y"]
    b = backend.infer({"x": np.ones((1, 4), np.float32)})["y"]
    assert not np.array_equal(a, b)


def test_scalar_first_input_means_batch_one() -> None:
    backend = FakeBackend((TensorSpec("s", (), np.float32),), (TensorSpec("y", (-1,), np.float32),))
    backend.load(CONFIG)
    assert backend.infer({"s": np.array(1.0, np.float32)})["y"].shape == (1,)


def test_fault_injection_nan_and_raise() -> None:
    backend = FakeBackend(
        INPUTS,
        OUTPUTS,
        faults=FaultPlan(nan_on_calls=frozenset({1}), raise_on_calls=frozenset({2})),
    )
    backend.load(CONFIG)
    first = backend.infer(_x())
    assert np.isnan(first["y"]).any()
    assert not np.isnan(first["ids"].astype(np.float64)).any()
    with pytest.raises(InferenceError, match="injected failure on call 2"):
        backend.infer(_x())
    third = backend.infer(_x())
    assert np.isfinite(third["y"]).all()
    assert backend.calls == 3


def test_metrics_injection_and_delay() -> None:
    metrics = InMemoryMetrics()
    backend = FakeBackend(INPUTS, OUTPUTS, faults=FaultPlan(delay_s=0.01), metrics=metrics)
    backend.load(CONFIG)
    backend.infer(_x())
    [latency] = metrics.values("backend.infer.latency_s")
    assert latency >= 0.01


def test_context_manager_closes() -> None:
    with FakeBackend(INPUTS, OUTPUTS) as backend:
        backend.load(CONFIG)
        backend.warmup(1)
    with pytest.raises(InferenceError, match="closed"):
        backend.infer(_x())

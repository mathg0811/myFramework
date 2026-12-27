"""ONNX Runtime backend (D-006). onnxruntime is imported only here (DP-6).

Risk R1: on Windows a CUDA / cuDNN mismatch makes ONNX Runtime fall back to CPU without an error.
This backend checks the providers that are actually active after creating the session and raises
:class:`BackendUnavailable` when the requested device is not among them (DP-4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import onnxruntime as ort

from visionarch.adapters.runtime.model_store import resolve_model_uri
from visionarch.shared.core.backend import BACKENDS, BackendCapabilities, BackendConfig
from visionarch.shared.core.errors import (
    BackendUnavailable,
    ConfigError,
    ContractViolation,
    InferenceError,
)
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.types import Device, Precision, TensorLike, TensorSpec

_ONNX_TYPES: dict[str, np.dtype[Any]] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(int8)": np.dtype(np.int8),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(bool)": np.dtype(np.bool_),
}

_PROVIDERS: dict[Device, str] = {
    Device.CPU: "CPUExecutionProvider",
    Device.CUDA: "CUDAExecutionProvider",
}

_OPTIMIZATION = {
    "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}

_OPTIONS = frozenset({"intra_op_num_threads", "inter_op_num_threads", "graph_optimization_level"})


def _spec(node: Any) -> TensorSpec:
    dtype = _ONNX_TYPES.get(node.type)
    if dtype is None:
        raise ConfigError(f"tensor {node.name!r} has unsupported type {node.type}")
    shape = tuple(d if isinstance(d, int) and d > 0 else -1 for d in node.shape)
    return TensorSpec(node.name, shape, dtype)


def runtime_info() -> dict[str, object]:
    """Version and available execution providers of the installed onnxruntime build."""
    return {"version": ort.__version__, "providers": list(ort.get_available_providers())}


class OnnxRuntimeBackend:
    """Runs ONNX models on CPU or CUDA through ONNX Runtime.

    ``model_uri`` is a local path, ``file://`` URI, or ``models://<name>`` resolved and
    hash-verified through the model store.

    ``BackendConfig.options`` accepts ``intra_op_num_threads``, ``inter_op_num_threads``, and
    ``graph_optimization_level`` (``disabled`` / ``basic`` / ``extended`` / ``all``). Precision is a
    property of the model file: requesting ``fp16`` requires a model with float16 inputs or outputs.

    Args:
        metrics: Metrics sink; records ``backend.infer.latency_s``.
    """

    capabilities = BackendCapabilities(
        devices=frozenset({Device.CPU, Device.CUDA}),
        precisions=frozenset({Precision.FP32, Precision.FP16}),
        dynamic_shapes=True,
    )

    def __init__(self, *, metrics: Metrics = NULL_METRICS) -> None:
        self._metrics = metrics
        self._session: ort.InferenceSession | None = None
        self._inputs: tuple[TensorSpec, ...] = ()
        self._outputs: tuple[TensorSpec, ...] = ()
        self._device = Device.CPU
        self._closed = False

    def load(self, config: BackendConfig) -> None:
        """Create the session; verify device, precision, and options."""
        if config.precision not in self.capabilities.precisions:
            raise BackendUnavailable(f"onnxruntime backend does not support {config.precision}")
        path = resolve_model_uri(config.model_uri)
        provider = _PROVIDERS[config.device]
        if config.device is Device.CUDA and hasattr(ort, "preload_dlls"):
            # Load CUDA / cuDNN from the nvidia-* wheels of the `gpu` extra, explicitly (ER-4).
            ort.preload_dlls()
        if provider not in ort.get_available_providers():
            raise BackendUnavailable(
                f"{provider} is not available in this onnxruntime build "
                f"(available: {ort.get_available_providers()}); install the matching extra"
            )
        providers: list[Any] = (
            [(provider, {"device_id": config.device_index})]
            if config.device is Device.CUDA
            else [provider]
        )
        try:
            session = ort.InferenceSession(
                str(path), sess_options=self._session_options(config.options), providers=providers
            )
        except Exception as exc:  # onnxruntime raises its own exception types
            raise ConfigError(f"onnxruntime cannot load {path}: {exc}") from exc
        active = session.get_providers()
        if provider not in active:
            raise BackendUnavailable(
                f"requested {provider} but onnxruntime runs with {active} — "
                "check the CUDA / cuDNN installation (risk R1); refusing to fall back silently"
            )
        inputs = tuple(_spec(node) for node in session.get_inputs())
        outputs = tuple(_spec(node) for node in session.get_outputs())
        if config.precision is Precision.FP16 and not any(
            spec.dtype == np.float16 for spec in (*inputs, *outputs)
        ):
            raise BackendUnavailable(f"{path} is not an FP16 model; export or convert it first")
        self._session, self._inputs, self._outputs = session, inputs, outputs
        self._device = config.device
        self._closed = False

    @property
    def input_specs(self) -> Sequence[TensorSpec]:
        """Input specs read from the model."""
        return self._inputs

    @property
    def output_specs(self) -> Sequence[TensorSpec]:
        """Output specs read from the model."""
        return self._outputs

    @property
    def active_providers(self) -> list[str]:
        """Execution providers of the loaded session (for environment reports)."""
        return [] if self._session is None else list(self._session.get_providers())

    def infer(self, inputs: Mapping[str, TensorLike]) -> dict[str, TensorLike]:
        """Validate inputs against the model's specs and run one forward pass."""
        session = self._require_session()
        expected = {spec.name for spec in self._inputs}
        if set(inputs) != expected:
            raise ContractViolation(f"inputs {sorted(inputs)} != model inputs {sorted(expected)}")
        for spec in self._inputs:
            spec.check(inputs[spec.name])
        with self._metrics.span(
            "backend.infer.latency_s", backend="onnxruntime", device=str(self._device)
        ):
            try:
                values = session.run(None, dict(inputs))
            except Exception as exc:  # onnxruntime raises its own exception types
                raise InferenceError(f"onnxruntime inference failed: {exc}") from exc
        return {
            spec.name: np.asarray(value) for spec, value in zip(self._outputs, values, strict=True)
        }

    def warmup(self, iterations: int = 3) -> None:
        """Run passes on zero inputs (dynamic axes use size 1)."""
        zeros = {
            spec.name: np.zeros(tuple(1 if d == -1 else d for d in spec.shape), spec.dtype)
            for spec in self._inputs
        }
        for _ in range(iterations):
            self.infer(zeros)

    def close(self) -> None:
        """Release the session; further calls fail."""
        self._session = None
        self._closed = True

    def _require_session(self) -> ort.InferenceSession:
        if self._closed:
            raise InferenceError("onnxruntime backend is closed")
        if self._session is None:
            raise InferenceError("onnxruntime backend used before load")
        return self._session

    @staticmethod
    def _session_options(options: Mapping[str, Any]) -> ort.SessionOptions:
        unknown = set(options) - _OPTIONS
        if unknown:
            raise ConfigError(
                f"unknown onnxruntime options: {sorted(unknown)}; accepted: {sorted(_OPTIONS)}"
            )
        session_options = ort.SessionOptions()
        for name in ("intra_op_num_threads", "inter_op_num_threads"):
            if name in options:
                value = options[name]
                if not isinstance(value, int) or value < 0:
                    raise ConfigError(f"onnxruntime option {name} must be a non-negative integer")
                setattr(session_options, name, value)
        if "graph_optimization_level" in options:
            level = options["graph_optimization_level"]
            if level not in _OPTIMIZATION:
                raise ConfigError(
                    f"graph_optimization_level must be one of {sorted(_OPTIMIZATION)}, "
                    f"got {level!r}"
                )
            session_options.graph_optimization_level = _OPTIMIZATION[level]
        return session_options


BACKENDS.add("onnxruntime", OnnxRuntimeBackend)

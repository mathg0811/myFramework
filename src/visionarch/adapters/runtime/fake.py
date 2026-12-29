"""Deterministic fake backend for CI and failure injection (`docs/ENGINEERING.md` §3).

``FakeBackend`` honours the full :class:`~visionarch.shared.core.backend.InferenceBackend` contract
without a model file or a GPU. Outputs are a deterministic function of the inputs, so pipeline
tests are reproducible. :class:`FaultPlan` reproduces runtime failure modes from
`docs/FAILURE_MODES.md` on demand.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from visionarch.shared.core.backend import BACKENDS, BackendCapabilities, BackendConfig
from visionarch.shared.core.errors import (
    BackendUnavailable,
    ConfigError,
    ContractViolation,
    InferenceError,
)
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.types import Device, Precision, TensorLike, TensorSpec


@dataclass(frozen=True, kw_only=True)
class FaultPlan:
    """Failures to inject, keyed by call number (1-based).

    Attributes:
        nan_on_calls: Calls whose outputs contain NaN (FM-RT-01).
        raise_on_calls: Calls that raise :class:`InferenceError` (FM-RT-06).
        delay_s: Extra latency added to every call (FM-TI-01).
    """

    nan_on_calls: frozenset[int] = frozenset()
    raise_on_calls: frozenset[int] = frozenset()
    delay_s: float = 0.0

    @classmethod
    def from_options(cls, options: Mapping[str, Any]) -> FaultPlan:
        """Build from ``BackendConfig.options["faults"]``-style data (lists become frozensets)."""
        unknown = set(options) - {"nan_on_calls", "raise_on_calls", "delay_s"}
        if unknown:
            raise ConfigError(f"unknown fault options: {sorted(unknown)}")
        try:
            return cls(
                nan_on_calls=frozenset(int(i) for i in options.get("nan_on_calls", ())),
                raise_on_calls=frozenset(int(i) for i in options.get("raise_on_calls", ())),
                delay_s=float(options.get("delay_s", 0.0)),
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"invalid fault options: {exc}") from None


FAKE_MODELS: dict[str, tuple[tuple[TensorSpec, ...], tuple[TensorSpec, ...]]] = {
    "detector": (
        (TensorSpec("images", (-1, 3, -1, -1), np.float32),),
        (
            TensorSpec("boxes", (-1, 16, 4), np.float32),
            TensorSpec("scores", (-1, 16), np.float32),
            TensorSpec("class_ids", (-1, 16), np.int64),
        ),
    ),
    "pose": (
        (TensorSpec("input", (-1, 3, 256, 192), np.float32),),
        (
            TensorSpec("simcc_x", (-1, 17, 384), np.float32),
            TensorSpec("simcc_y", (-1, 17, 512), np.float32),
        ),
    ),
}
"""Built-in fake models addressed as ``fake://<name>``: their input and output specs, as a real
backend would read them from a model file."""

FAKE_SCHEME = "fake://"


class FakeBackend:
    """A CPU-only backend with input-derived deterministic outputs.

    Specs come either from the constructor (tests) or, like a real backend, from the model:
    ``BackendConfig.model_uri = "fake://<name>"`` selects an entry of :data:`FAKE_MODELS`.
    ``BackendConfig.options["faults"]`` configures a :class:`FaultPlan` from config.

    Args:
        input_specs: Inputs the fake model accepts (optional when loading ``fake://<name>``).
        output_specs: Outputs it produces. ``-1`` axes take the size of axis 0 of the first input
            (the batch), or 1 if the first input has no such axis.
        faults: Failure injection plan (overridden by ``options["faults"]`` at load).
        metrics: Metrics sink; records ``backend.infer.latency_s``.
    """

    capabilities = BackendCapabilities(
        devices=frozenset({Device.CPU}),
        precisions=frozenset({Precision.FP32, Precision.FP16}),
        dynamic_shapes=True,
    )

    def __init__(
        self,
        input_specs: Sequence[TensorSpec] = (),
        output_specs: Sequence[TensorSpec] = (),
        *,
        faults: FaultPlan | None = None,
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if bool(input_specs) != bool(output_specs):
            raise ContractViolation("FakeBackend needs both input and output specs, or neither")
        self._input_specs = tuple(input_specs)
        self._output_specs = tuple(output_specs)
        self._faults = faults or FaultPlan()
        self._metrics = metrics
        self._config: BackendConfig | None = None
        self._closed = False
        self._calls = 0

    def load(self, config: BackendConfig) -> None:
        """Accept the config only if the requested device and precision are supported."""
        if config.device not in self.capabilities.devices:
            raise BackendUnavailable(f"FakeBackend runs on CPU only; {config.device} was requested")
        if config.precision not in self.capabilities.precisions:
            raise BackendUnavailable(f"FakeBackend does not support {config.precision}")
        if config.model_uri.startswith(FAKE_SCHEME):
            name = config.model_uri.removeprefix(FAKE_SCHEME)
            if name not in FAKE_MODELS:
                raise ConfigError(f"unknown fake model {name!r}; known: {sorted(FAKE_MODELS)}")
            self._input_specs, self._output_specs = FAKE_MODELS[name]
        elif not self._input_specs:
            raise ConfigError(
                f"FakeBackend needs specs or a 'fake://<name>' model_uri, got {config.model_uri!r}"
            )
        unknown = set(config.options) - {"faults"}
        if unknown:
            raise ConfigError(f"unknown FakeBackend options: {sorted(unknown)}")
        if "faults" in config.options:
            faults = config.options["faults"]
            if not isinstance(faults, Mapping):
                raise ConfigError("FakeBackend option 'faults' must be a mapping")
            self._faults = FaultPlan.from_options(faults)
        self._config = config
        self._closed = False

    @property
    def input_specs(self) -> Sequence[TensorSpec]:
        """Input tensor specs."""
        return self._input_specs

    @property
    def output_specs(self) -> Sequence[TensorSpec]:
        """Output tensor specs."""
        return self._output_specs

    @property
    def calls(self) -> int:
        """Number of ``infer`` calls so far (including warmup)."""
        return self._calls

    def infer(self, inputs: Mapping[str, TensorLike]) -> dict[str, TensorLike]:
        """Validate inputs, then return deterministic outputs derived from them."""
        if self._closed:
            raise InferenceError("FakeBackend is closed")
        if self._config is None:
            raise InferenceError("FakeBackend.infer called before load")
        self._check_inputs(inputs)
        self._calls += 1
        with self._metrics.span("backend.infer.latency_s", backend="fake"):
            if self._faults.delay_s > 0:
                time.sleep(self._faults.delay_s)
            if self._calls in self._faults.raise_on_calls:
                raise InferenceError(f"injected failure on call {self._calls}")
            outputs = self._outputs(inputs)
            if self._calls in self._faults.nan_on_calls:
                for value in outputs.values():
                    if np.issubdtype(value.dtype, np.floating):
                        value.flat[0] = np.nan
            return outputs

    def warmup(self, iterations: int = 3) -> None:
        """Run ``iterations`` passes on zero inputs."""
        zeros = {
            spec.name: np.zeros(tuple(1 if d == -1 else d for d in spec.shape), spec.dtype)
            for spec in self._input_specs
        }
        for _ in range(iterations):
            self.infer(zeros)

    def close(self) -> None:
        """Mark the backend closed; further calls fail."""
        self._closed = True

    def __enter__(self) -> FakeBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ internals

    def _check_inputs(self, inputs: Mapping[str, TensorLike]) -> None:
        expected = {spec.name for spec in self._input_specs}
        if set(inputs) != expected:
            raise ContractViolation(f"inputs {sorted(inputs)} != expected {sorted(expected)}")
        for spec in self._input_specs:
            spec.check(inputs[spec.name])

    def _outputs(self, inputs: Mapping[str, TensorLike]) -> dict[str, TensorLike]:
        digest = hashlib.sha256()
        for spec in self._input_specs:
            digest.update(np.ascontiguousarray(inputs[spec.name]).tobytes())
        rng = np.random.default_rng(int.from_bytes(digest.digest()[:8], "little"))
        first = inputs[self._input_specs[0].name]
        batch = int(first.shape[0]) if first.ndim > 0 else 1
        outputs: dict[str, TensorLike] = {}
        for spec in self._output_specs:
            shape = tuple(batch if d == -1 else d for d in spec.shape)
            if np.issubdtype(spec.dtype, np.floating):
                outputs[spec.name] = rng.random(shape).astype(spec.dtype)
            else:
                outputs[spec.name] = rng.integers(0, 100, size=shape).astype(spec.dtype)
        return outputs


BACKENDS.add("fake", FakeBackend)

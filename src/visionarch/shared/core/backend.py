"""Inference backend: the runtime boundary (`docs/ARCHITECTURE.md` §5.4).

A backend turns tensors into tensors and knows nothing about tasks or model semantics, so the
runtime (ONNX Runtime, TensorRT, a fake) can change without touching any task code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from visionarch.shared.core.errors import ContractViolation
from visionarch.shared.core.registry import Registry
from visionarch.shared.core.types import Device, Precision, TensorLike, TensorSpec


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """What a backend implementation can do.

    Attributes:
        devices: Devices it can run on.
        precisions: Precisions it supports.
        dynamic_shapes: Whether inputs may vary along ``-1`` axes.
        supports_device_buffers: Whether it accepts device-resident buffers (Phase 2 zero-copy).
    """

    devices: frozenset[Device]
    precisions: frozenset[Precision]
    dynamic_shapes: bool
    supports_device_buffers: bool = False


@dataclass(frozen=True, kw_only=True)
class BackendConfig:
    """How to load one model on one backend.

    Attributes:
        model_uri: Local path or remote URI, resolved through the model manifest (principle P5).
        device: Requested device; a backend must verify that this device is actually used.
        precision: Requested precision.
        device_index: GPU index for multi-GPU machines.
        options: Backend-specific options, isolated from the common contract.
    """

    model_uri: str
    device: Device = Device.CPU
    precision: Precision = Precision.FP32
    device_index: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model_uri:
            raise ContractViolation("BackendConfig.model_uri must not be empty")
        if self.device_index < 0:
            raise ContractViolation("BackendConfig.device_index must be >= 0")
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))


class InferenceBackend(Protocol):
    """Tensors in → tensors out.

    Contract (verified by ``tests/contract/test_backend_contract.py``):
    - ``load`` raises :class:`BackendUnavailable` if the requested device or precision is not
      what will run.
    - ``infer`` validates inputs against ``input_specs`` (:class:`ContractViolation`) and returns
      exactly the tensors named in ``output_specs``, matching their specs.
    - Identical inputs give identical outputs for deterministic models.
    - ``infer`` after ``close`` raises :class:`InferenceError`.
    """

    capabilities: BackendCapabilities

    def load(self, config: BackendConfig) -> None:
        """Load the model; verify the device and precision actually in use."""
        ...

    @property
    def input_specs(self) -> Sequence[TensorSpec]:
        """Input tensor specs (available after ``load``)."""
        ...

    @property
    def output_specs(self) -> Sequence[TensorSpec]:
        """Output tensor specs (available after ``load``)."""
        ...

    def infer(self, inputs: Mapping[str, TensorLike]) -> dict[str, TensorLike]:
        """Run one forward pass."""
        ...

    def warmup(self, iterations: int = 3) -> None:
        """Run dummy passes so the first real call is not slow."""
        ...

    def close(self) -> None:
        """Release all resources; further ``infer`` calls fail."""
        ...


BACKENDS: Registry[type[InferenceBackend]] = Registry("backend")

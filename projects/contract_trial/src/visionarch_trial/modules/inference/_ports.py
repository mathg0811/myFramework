"""What the inference module needs from adapters."""

from collections.abc import Mapping
from typing import Protocol

from visionarch_trial.shared.types import Array, Head, Observation


class RuntimePort(Protocol):
    """Runs one model file: tensors in, tensors out (ONNX Runtime, TensorRT, PyTorch, remote)."""

    def run(self, tensors: Mapping[str, Array], timeout_s: float | None) -> Mapping[str, Array]:
        """Execute once; raises DependencyTimeoutError after timeout_s."""
        ...


class CodecPort(Protocol):
    """Turns observations into tensors and tensors into heads, for one model family."""

    def encode(self, observations: tuple[Observation, ...]) -> tuple[Mapping[str, Array], object]:
        """Tensors of one batch, and whatever decode needs to map results back."""
        ...

    def decode(
        self, tensors: Mapping[str, Array], context: object
    ) -> tuple[Mapping[str, Head], ...]:
        """Heads of every observation, in its own coordinates."""
        ...


class CombinerPort(Protocol):
    """Merges the same head of several models."""

    def combine(self, heads: tuple[Head, ...]) -> Head:
        """One head, with the disagreement as its uncertainty."""
        ...

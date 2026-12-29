"""What the optimization module needs from adapters."""

from __future__ import annotations

from typing import Protocol

from visionarch_trial.shared.types import FileRef, ModelArtifact, Observation, OptimizePlan


class OptimizerPort(Protocol):
    """An external optimizer (ONNX tools, TensorRT compiler, quantizer)."""

    def optimize(
        self, artifact: ModelArtifact, plan: OptimizePlan, calibration: tuple[Observation, ...]
    ) -> tuple[FileRef, ...]:
        """Files of the optimized model."""
        ...

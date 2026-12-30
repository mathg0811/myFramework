"""Precision changes of ONNX files behind ``OptimizerPort``."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import onnx
from onnxconverter_common import float16
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from visionarch.adapters.files import FileStore
from visionarch.shared.errors import (
    ContractViolationError,
    DependencyFailureError,
    InvalidInputError,
)
from visionarch.shared.types import (
    Array,
    FileRef,
    ModelArtifact,
    ModelSpec,
    Observation,
    OptimizePlan,
)


class Encoder(Protocol):
    """The part of a codec that calibration needs."""

    def encode(self, observations: tuple[Observation, ...]) -> tuple[Mapping[str, Array], object]:
        """Tensors of one batch."""
        ...


class CodecFactory(Protocol):
    """Builds the codec of a model."""

    def __call__(self, spec: ModelSpec, /) -> Encoder:
        """The codec."""
        ...


class _Calibration(CalibrationDataReader):  # type: ignore[misc]
    def __init__(self, codec: Encoder, observations: tuple[Observation, ...]) -> None:
        self._rows = iter([codec.encode((o,))[0] for o in observations])

    def get_next(self) -> Any:
        return next(self._rows, None)


class OnnxOptimizer:
    """``fp32`` keeps the file, ``fp16`` converts it, ``int8`` quantizes it with real inputs."""

    def __init__(self, store: FileStore, codec: CodecFactory) -> None:
        self._store, self._codec = store, codec

    def optimize(
        self, artifact: ModelArtifact, plan: OptimizePlan, calibration: tuple[Observation, ...]
    ) -> tuple[FileRef, ...]:
        """One new file, or the old one for ``fp32``."""
        if artifact.format != "onnx" or plan.format != "onnx":
            raise InvalidInputError("this optimizer reads and writes ONNX files only")
        source = self._store.path(artifact.files[0])
        if plan.precision == "fp32":
            return artifact.files
        if plan.precision not in {"fp16", "int8"}:
            raise InvalidInputError(f"unknown precision {plan.precision!r}")
        rows = _Calibration(self._codec(artifact.spec), calibration)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "model.onnx"
            try:
                if plan.precision == "fp16":
                    model = float16.convert_float_to_float16(onnx.load(str(source)))
                    onnx.save(model, str(target))
                else:
                    _quantize(source, target, rows, list(plan.params.get("operators", ["Conv"])))
            except Exception as error:  # the libraries have no common base class
                raise DependencyFailureError(
                    f"{source.name} to {plan.precision}: {error}"
                ) from error
            try:
                onnx.checker.check_model(str(target))
            except Exception as error:
                raise ContractViolationError(f"the converted file is invalid: {error}") from error
            name = f"{source.stem}-{plan.precision}.onnx"
            return (self._store.save(name, target.read_bytes()),)


def _quantize(source: Path, target: Path, rows: _Calibration, operators: list[str]) -> None:
    prepared = target.with_name("prepared.onnx")
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    quantize_static(
        str(prepared),
        str(target),
        rows,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=operators,
    )

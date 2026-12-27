"""Local model transforms for derived models (``derive://<transform>/<model>``; D-038).

The only module that imports ``onnx`` and ``onnxconverter_common`` (DP-6); both come with the
``convert`` extra. A transform reads one ONNX file and writes another; the store records the hash of
the result on first use (the output depends on the converter version, so it is not pinned).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

from visionarch.shared.core.errors import ConfigError

try:
    import onnx
    from onnxconverter_common import float16
except ImportError as exc:  # pragma: no cover - the convert extra is part of the dev group
    raise ConfigError(
        f"model transforms need the convert extra ({exc.name} is missing): uv sync --extra convert"
    ) from None

Transform = Callable[[Path, Path], None]


def to_fp16(source: Path, target: Path) -> None:
    """FP32 → FP16 weights, activations, inputs, and outputs.

    Inputs and outputs become float16 too, so the backend sees an FP16 model (risk R3) and task
    models cast their tensors to the declared input dtype. Ops without FP16 kernels keep FP32 behind
    casts (the converter's default block list).
    """
    model = onnx.load(str(source))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the converter warns about values clipped to FP16 range
        converted = float16.convert_float_to_float16(model, keep_io_types=False)
    onnx.checker.check_model(converted)
    onnx.save(converted, str(target))


TRANSFORMS: dict[str, Transform] = {"fp16": to_fp16}

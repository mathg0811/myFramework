"""Time and basic value types shared by every layer (`docs/ARCHITECTURE.md` §5.1)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import DTypeLike, NDArray

from visionarch.shared.core.errors import ContractViolation

TensorLike: TypeAlias = NDArray[Any]
"""Backend I/O tensor: a numpy array now; DLPack-compatible device buffers in Phase 2."""


def freeze_array(array: NDArray[Any]) -> NDArray[Any]:
    """Return a read-only view of ``array`` without copying.

    Core types store arrays through this function, so stages running in different threads can
    share them without one stage mutating another's data. The producer must not mutate the
    original after handing it over.
    """
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True, slots=True)
class Timestamp:
    """A point in time on a named clock (principle P3).

    Attributes:
        t_ns: Nanoseconds on that clock.
        clock: Clock domain, e.g. ``"cam0"``, ``"sim"``, ``"system"``. Times on different clocks
            are not comparable.
    """

    t_ns: int
    clock: str

    def __post_init__(self) -> None:
        if not isinstance(self.t_ns, int) or isinstance(self.t_ns, bool):
            raise ContractViolation(
                f"Timestamp.t_ns must be int nanoseconds, got {type(self.t_ns).__name__}"
            )
        if not self.clock:
            raise ContractViolation("Timestamp.clock must name a clock domain")

    def seconds_since(self, earlier: Timestamp) -> float:
        """Seconds elapsed since ``earlier``; both must be on the same clock."""
        if earlier.clock != self.clock:
            raise ContractViolation(
                f"cannot compare times on different clocks: {earlier.clock!r} vs {self.clock!r}"
            )
        return (self.t_ns - earlier.t_ns) / 1e9


class Device(StrEnum):
    """Compute device. Jetson is CUDA too; unified memory is exposed as a backend capability."""

    CPU = "cpu"
    CUDA = "cuda"


class Precision(StrEnum):
    """Numeric precision a backend runs a model in."""

    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Name, shape, and dtype of a backend input or output.

    Attributes:
        name: Tensor name as the model defines it.
        shape: Dimensions; ``-1`` marks a dynamic axis.
        dtype: Anything numpy accepts as a dtype; normalized to ``np.dtype`` at construction.
    """

    name: str
    shape: tuple[int, ...]
    dtype: DTypeLike

    def __post_init__(self) -> None:
        if not self.name:
            raise ContractViolation("TensorSpec.name must not be empty")
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        if any(d == 0 or d < -1 for d in self.shape):
            raise ContractViolation(
                f"TensorSpec {self.name!r}: dims must be positive or -1, got {self.shape}"
            )

    def check(self, array: TensorLike) -> None:
        """Raise :class:`ContractViolation` if ``array`` does not match this spec."""
        if array.dtype != self.dtype:
            raise ContractViolation(
                f"tensor {self.name!r}: dtype {array.dtype} != expected {self.dtype}"
            )
        if array.ndim != len(self.shape):
            raise ContractViolation(
                f"tensor {self.name!r}: rank {array.ndim} != expected {len(self.shape)}"
            )
        for axis, (actual, expected) in enumerate(zip(array.shape, self.shape, strict=True)):
            if expected != -1 and actual != expected:
                raise ContractViolation(
                    f"tensor {self.name!r}: axis {axis} has size {actual}, expected {expected}"
                )

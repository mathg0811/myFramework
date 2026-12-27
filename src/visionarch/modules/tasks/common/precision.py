"""Precision tag of a model's input tensor, recorded in ``model_id`` (FM-RT-03)."""

from __future__ import annotations

import numpy as np
from numpy.typing import DTypeLike


def precision_tag(dtype: DTypeLike) -> str:
    """``""`` for float32 (the default), else ``"-fp16"``, ``"-int8"``, ... for ``model_id``."""
    resolved = np.dtype(dtype)
    if resolved == np.float32:
        return ""
    if resolved.kind == "f":
        return f"-fp{resolved.itemsize * 8}"
    return f"-{resolved.name}"

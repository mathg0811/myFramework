"""ONNX Runtime behind ``RuntimePort``."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import onnxruntime as ort

from visionarch.shared.errors import (
    ContractViolationError,
    DependencyFailureError,
    DependencyTimeoutError,
    DependencyUnavailableError,
    InvalidInputError,
)
from visionarch.shared.types import Array

PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}


class OrtRuntime:
    """One loaded model. A device that is not really used is an error, never a silent fallback."""

    def __init__(
        self, path: Path, device: str = "cpu", threads: int = 0, precision: str = "fp32"
    ) -> None:
        if device not in PROVIDERS:
            raise InvalidInputError(f"unknown device {device!r}: {sorted(PROVIDERS)}")
        provider = PROVIDERS[device]
        if provider not in ort.get_available_providers():
            raise DependencyUnavailableError(f"this ONNX Runtime has no {provider}")
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA libraries from the wheels of the gpu extra (Windows)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Waiting threads of one model would otherwise take the processor from the next model.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            self._session = ort.InferenceSession(str(path), options, providers=[provider])
        except Exception as error:  # the library has no common base class of its own
            raise DependencyUnavailableError(f"cannot load {path.name}: {error}") from error
        if provider not in self._session.get_providers():
            raise DependencyUnavailableError(f"{provider} was requested but is not active")
        self._types: dict[str, Any] = {
            node.name: np.float16 if "float16" in node.type else np.float32
            for node in self._session.get_inputs()
            if "float" in node.type
        }
        if precision == "fp16" and np.float16 not in self._types.values():
            raise ContractViolationError(f"{path.name} is registered as fp16 but is not")

    def run(self, tensors: Mapping[str, Array], timeout_s: float | None) -> Mapping[str, Array]:
        """Execute once; a run over time is terminated between two operators."""
        if timeout_s is not None and timeout_s <= 0:
            raise DependencyTimeoutError("no time left for the model")
        feed = {
            name: value.astype(self._types.get(name, value.dtype), copy=False)
            for name, value in tensors.items()
        }
        options, late = ort.RunOptions(), threading.Event()

        def stop() -> None:
            late.set()
            options.terminate = True

        timer = threading.Timer(timeout_s, stop) if timeout_s is not None else None
        started = perf_counter()
        if timer is not None:
            timer.start()
        try:
            values = self._session.run(None, feed, options)
        except Exception as error:  # the library has no common base class of its own
            if late.is_set():
                raise DependencyTimeoutError(f"no result within {timeout_s} s") from error
            raise DependencyFailureError(f"ONNX Runtime: {error}") from error
        finally:
            if timer is not None:
                timer.cancel()
        # The timer thread itself can wake up late, so the time is also measured here.
        if timeout_s is not None and (late.is_set() or perf_counter() - started > timeout_s):
            raise DependencyTimeoutError(f"no result within {timeout_s} s")
        names = [node.name for node in self._session.get_outputs()]
        return {
            name: value.astype(np.float32) if value.dtype == np.float16 else value
            for name, value in zip(names, values, strict=True)
        }

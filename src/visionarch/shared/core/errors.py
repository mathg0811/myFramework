"""Error taxonomy (`docs/ARCHITECTURE.md` §5.10).

Every error raised by visionarch derives from :class:`VisionArchError`, so callers can tell
framework errors from unexpected ones and the fallback policy can react to the precise failure.
"""

from __future__ import annotations


class VisionArchError(Exception):
    """Base class of all visionarch errors."""


class ConfigError(VisionArchError):
    """Invalid configuration or assembly, detected before any data flows (fail fast)."""


class ContractViolation(VisionArchError):
    """An implementation or a value broke an interface contract (shape, dtype, range, stream)."""


class SourceError(VisionArchError):
    """An observation source failed: decode error, abnormal end of stream."""


class InferenceError(VisionArchError):
    """Base class of failures while running a model."""


class BackendUnavailable(InferenceError):
    """The requested device, precision, or runtime is not what actually runs (never silent)."""


class InferenceTimeout(InferenceError):
    """A model call exceeded its time budget."""


class NumericalInstability(InferenceError):
    """A model produced non-finite numbers (NaN / Inf), typically FP16 overflow."""

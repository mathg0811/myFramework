"""Fallback policies: reactions to inference failures (`docs/ARCHITECTURE.md` §5.7)."""

from __future__ import annotations

from collections import OrderedDict

from visionarch.shared.core.errors import (
    BackendUnavailable,
    ConfigError,
    InferenceError,
    NumericalInstability,
)
from visionarch.shared.core.guard import FALLBACK_POLICIES, FallbackAction
from visionarch.shared.core.observation import Observation

_TRACKED_OBSERVATIONS = 256


class DefaultFallbackPolicy:
    """Retry transient failures, then degrade; never hide a lost device.

    - :class:`BackendUnavailable` → ``on_backend_unavailable`` (default ``ABORT``): a lost device is
      not transient.
    - :class:`NumericalInstability` → ``on_numerical`` without retry (default ``EMIT_EMPTY``): it is
      deterministic for the same input; set ``SWITCH_BACKEND`` when an FP32 / CPU fallback model is
      configured (FM-RT-01).
    - Any other :class:`InferenceError` → ``RETRY`` up to ``max_retries`` times per observation,
      then ``on_exhausted`` (default ``EMIT_EMPTY``) (FM-RT-06).

    Args:
        max_retries: Retries per observation for transient failures.
        on_exhausted: Action after the retries are used up.
        on_numerical: Action for non-finite outputs.
        on_backend_unavailable: Action when the device or runtime is gone.
    """

    def __init__(
        self,
        *,
        max_retries: int = 1,
        on_exhausted: FallbackAction = FallbackAction.EMIT_EMPTY,
        on_numerical: FallbackAction = FallbackAction.EMIT_EMPTY,
        on_backend_unavailable: FallbackAction = FallbackAction.ABORT,
    ) -> None:
        if max_retries < 0:
            raise ConfigError("max_retries must be >= 0")
        for name, action in (("on_exhausted", on_exhausted), ("on_numerical", on_numerical)):
            if action is FallbackAction.RETRY:
                raise ConfigError(f"{name} cannot be RETRY (it would never terminate)")
        self._max_retries = max_retries
        self._on_exhausted = FallbackAction(on_exhausted)
        self._on_numerical = FallbackAction(on_numerical)
        self._on_unavailable = FallbackAction(on_backend_unavailable)
        self._attempts: OrderedDict[tuple[str, int], int] = OrderedDict()

    def on_error(self, error: InferenceError, obs: Observation) -> FallbackAction:
        """Choose a reaction for this failure."""
        if isinstance(error, BackendUnavailable):
            return self._on_unavailable
        if isinstance(error, NumericalInstability):
            return self._on_numerical
        key = (obs.source_id, obs.obs_id)
        attempts = self._attempts.pop(key, 0) + 1
        self._attempts[key] = attempts
        while len(self._attempts) > _TRACKED_OBSERVATIONS:
            self._attempts.popitem(last=False)
        return FallbackAction.RETRY if attempts <= self._max_retries else self._on_exhausted


FALLBACK_POLICIES.add("default", DefaultFallbackPolicy)

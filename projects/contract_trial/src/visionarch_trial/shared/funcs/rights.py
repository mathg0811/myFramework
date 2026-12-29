"""Pure helpers for the rights recorded on samples and weights."""

from __future__ import annotations

from collections.abc import Iterable

from visionarch_trial.shared.types import License, Sample

_ORDER = (License.OPEN, License.PRIVATE, License.UNKNOWN)


def strictest(licenses: Iterable[License]) -> License:
    """The licence that limits a combination; OPEN for an empty one."""
    return max(licenses, key=_ORDER.index, default=License.OPEN)


def bound_to_this_machine(samples: Iterable[Sample]) -> tuple[str, ...]:
    """Identifiers of the samples that may not be sent elsewhere."""
    return tuple(sample.sample_id for sample in samples if not sample.remote_allowed)

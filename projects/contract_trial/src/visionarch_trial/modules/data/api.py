"""Public entry point of the data module."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from visionarch_trial.modules.data._ports import LabelToolPort, StorePort
from visionarch_trial.shared.errors import InvalidInputError
from visionarch_trial.shared.types import (
    DatasetVersion,
    Label,
    Level,
    License,
    ReviewItem,
    Sample,
    Verdict,
)


@dataclass(frozen=True, slots=True)
class IngestItem:
    """A recording to take in, with the rights that apply to it."""

    sample_id: str
    group_id: str
    uris: tuple[str, ...]
    license: License = License.UNKNOWN
    remote_allowed: bool = False
    rights_note: str = ""


@dataclass(frozen=True, slots=True)
class ReviewPlan:
    """How many items to select, and how to spread them."""

    budget: int
    per_sample: int
    min_gap: int


@dataclass(frozen=True, slots=True)
class DatasetPlan:
    """Name, split shares (sum 1), and the version whose splits must be kept."""

    name: str
    version: str
    shares: Mapping[str, float]
    previous: DatasetVersion | None = None


class Purpose(StrEnum):
    """A use of data that its licence may forbid."""

    TRAIN = "train"
    TRAIN_REMOTE = "train_remote"
    PUBLISH_DATA = "publish_data"
    PUBLISH_MODEL = "publish_model"


def ingest(items: tuple[IngestItem, ...], store: StorePort) -> tuple[Sample, ...]:
    """Store recordings and describe them as samples."""
    if len({item.sample_id for item in items}) != len(items):
        raise InvalidInputError("sample_id must be unique")
    return tuple(
        Sample(
            sample_id=item.sample_id,
            group_id=item.group_id,
            files=tuple(store.put(uri) for uri in item.uris),
            license=item.license,
            remote_allowed=item.remote_allowed,
            rights_note=item.rights_note,
        )
        for item in items
    )


def select_for_review(
    candidates: tuple[ReviewItem, ...], plan: ReviewPlan
) -> tuple[ReviewItem, ...]:
    """Highest priority first, spread over samples and time."""
    chosen: list[ReviewItem] = []
    for item in sorted(candidates, key=lambda c: (-c.priority, c.sample_id, c.seq)):
        same = [c for c in chosen if c.sample_id == item.sample_id]
        near = any(abs(c.seq - item.seq) < plan.min_gap for c in same)
        if len(chosen) < plan.budget and len(same) < plan.per_sample and not near:
            chosen.append(item)
    return tuple(chosen)


def request_labels(items: tuple[ReviewItem, ...], tool: LabelToolPort) -> str:
    """Hand items to the labelling tool and return its ticket."""
    if not items:
        raise InvalidInputError("nothing to label")
    return tool.push(items)


def collect_labels(ticket: str, tool: LabelToolPort) -> tuple[Label, ...] | None:
    """Finished labels, or None while the task is open."""
    return tool.pull(ticket)


def _split_of(group_id: str, plan: DatasetPlan) -> str:
    draw = int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    total = 0.0
    for name, share in plan.shares.items():
        total += share
        if draw <= total:
            return name
    return next(reversed(list(plan.shares)))


def build_version(
    samples: tuple[Sample, ...], labels: tuple[Label, ...], plan: DatasetPlan
) -> DatasetVersion:
    """Split by group; groups of the previous version keep their split."""
    if not math.isclose(sum(plan.shares.values()), 1.0):
        raise InvalidInputError("split shares must sum to 1")
    known = {sample.sample_id: sample.group_id for sample in samples}
    if len(known) != len(samples):
        raise InvalidInputError("sample_id must be unique")
    kept: dict[str, str] = {}
    if plan.previous is not None:
        old = {s.sample_id: s.group_id for s in plan.previous.samples}
        for split, ids in plan.previous.splits.items():
            kept.update({old[sample_id]: split for sample_id in ids})
    if any(label.sample_id not in known for label in labels):
        raise InvalidInputError("a label refers to an unknown sample")
    splits: dict[str, list[str]] = {name: [] for name in plan.shares}
    for sample_id, group_id in known.items():
        split = kept.get(group_id) or _split_of(group_id, plan)
        splits.setdefault(split, []).append(sample_id)
    best: dict[tuple[str, int, str], Label] = {}
    for label in sorted(labels, key=lambda x: x.origin.startswith("human:")):
        best[(label.sample_id, label.seq, label.head)] = label
    return DatasetVersion(
        name=plan.name,
        version=plan.version,
        samples=samples,
        labels=tuple(best.values()),
        splits={name: tuple(ids) for name, ids in splits.items()},
    )


def check_use(dataset: DatasetVersion, purpose: Purpose) -> tuple[Verdict, ...]:
    """One REJECT per sample whose rights forbid the purpose."""
    verdicts = []
    for sample in dataset.samples:
        forbidden = {
            Purpose.TRAIN: False,
            Purpose.TRAIN_REMOTE: not sample.remote_allowed,
            Purpose.PUBLISH_DATA: sample.license is not License.OPEN,
            Purpose.PUBLISH_MODEL: sample.license is not License.OPEN,
        }[purpose]
        if forbidden:
            verdicts.append(
                Verdict(Level.REJECT, "data_rights", sample.sample_id, f"not allowed: {purpose}")
            )
    return tuple(verdicts)

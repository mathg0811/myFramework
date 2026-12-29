"""Choose the frames most worth a human's time (ADR-0001 ``review_select``).

The guardrails that contain failures at inference time point at likely teacher mistakes here: a
frame earns priority from its non-passing verdicts and from low confidence. Selection is greedy by
priority under a budget, at most ``per_clip`` frames per clip, and at least ``min_gap`` frames apart
within a clip (neighbouring frames are near-duplicates). Ties break by ``(clip_id, frame)``, so the
same signals always give the same queue.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from visionarch.shared.core.errors import ConfigError
from visionarch_data.contracts.review import FrameSignals, ReviewItem, ReviewQueue

# Verdict levels of the pipeline, plus the teacher-run signals of pseudo_label ("<output>:missing",
# "pseudo_label:invalid_instance").
DEFAULT_LEVEL_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {"rejected": 1.0, "flagged": 0.5, "missing": 1.0, "invalid_instance": 1.0}
)


@dataclass(frozen=True, kw_only=True)
class SelectionPolicy:
    """How frames are scored and picked.

    Attributes:
        budget: Maximum number of frames in the queue.
        per_clip: Maximum frames per clip.
        min_gap: Minimum frame distance between two picks of the same clip.
        level_weights: Verdict level (or teacher signal) → priority added per occurrence.
        confidence_weight: Weight of ``1 - mean keypoint score``.
        min_priority: Frames below this are never queued (nothing suspicious about them).
    """

    budget: int = 200
    per_clip: int = 50
    min_gap: int = 5
    level_weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_LEVEL_WEIGHTS))
    confidence_weight: float = 1.0
    min_priority: float = 0.3

    def __post_init__(self) -> None:
        if self.budget < 1 or self.per_clip < 1 or self.min_gap < 0:
            raise ConfigError("budget and per_clip must be >= 1, min_gap >= 0")


def review_select(
    signals: Sequence[FrameSignals], policy: SelectionPolicy, *, name: str
) -> ReviewQueue:
    """Score every frame and pick the queue (see the module docstring)."""
    scored = []
    for signal in signals:
        priority, reasons = _score(signal, policy)
        if priority >= policy.min_priority and reasons:
            scored.append((priority, signal, reasons))
    scored.sort(key=lambda s: (-s[0], s[1].clip_id, s[1].frame))
    picked: dict[str, list[int]] = {}
    items: list[ReviewItem] = []
    for priority, signal, reasons in scored:
        frames = picked.setdefault(signal.clip_id, [])
        if len(frames) >= policy.per_clip:
            continue
        if any(abs(signal.frame - f) < policy.min_gap for f in frames):
            continue
        frames.append(signal.frame)
        items.append(
            ReviewItem(
                clip_id=signal.clip_id, frame=signal.frame, priority=priority, reasons=reasons
            )
        )
        if len(items) == policy.budget:
            break
    return ReviewQueue(name=name, items=tuple(items))


def _score(signal: FrameSignals, policy: SelectionPolicy) -> tuple[float, tuple[str, ...]]:
    priority = 0.0
    reasons: list[str] = []
    for verdict in signal.verdicts:
        level = verdict.rsplit(":", 1)[-1]
        weight = policy.level_weights.get(level, 0.0)
        if weight > 0:
            priority += weight
            reasons.append(verdict)
    doubt = (1.0 - signal.mean_keypoint_score) * policy.confidence_weight
    if signal.instances and doubt > 0:
        priority += doubt
        reasons.append(f"mean keypoint score {signal.mean_keypoint_score:.2f}")
    return priority, tuple(reasons)

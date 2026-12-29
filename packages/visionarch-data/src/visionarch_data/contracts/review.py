"""Signals from a teacher run and the review queue built from them (ADR-0001 §4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from visionarch.shared.core.errors import ContractViolation


@dataclass(frozen=True, kw_only=True)
class FrameSignals:
    """What the teacher pipeline said about one frame, besides the annotation itself.

    Attributes:
        clip_id: Clip id.
        frame: Frame index.
        instances: People in the teacher's output after guardrails.
        min_box_score: Lowest person score (1.0 when there is nobody).
        mean_keypoint_score: Mean keypoint confidence over all people (1.0 when there is nobody).
        verdicts: ``"<rule_id>:<level>"`` for every non-passing verdict, in order.
    """

    clip_id: str
    frame: int
    instances: int
    min_box_score: float
    mean_keypoint_score: float
    verdicts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.frame < 0 or self.instances < 0 or not self.clip_id:
            raise ContractViolation(f"invalid frame signals for {self.clip_id}#{self.frame}")
        for value in (self.min_box_score, self.mean_keypoint_score):
            if not 0 <= value <= 1:
                raise ContractViolation(f"frame signals: score {value} outside [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {
            "clip_id": self.clip_id,
            "frame": self.frame,
            "instances": self.instances,
            "min_box_score": round(self.min_box_score, 4),
            "mean_keypoint_score": round(self.mean_keypoint_score, 4),
            "verdicts": list(self.verdicts),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameSignals:
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            clip_id=str(data["clip_id"]),
            frame=int(data["frame"]),
            instances=int(data["instances"]),
            min_box_score=float(data["min_box_score"]),
            mean_keypoint_score=float(data["mean_keypoint_score"]),
            verdicts=tuple(str(v) for v in data.get("verdicts", ())),
        )


@dataclass(frozen=True, kw_only=True)
class ReviewItem:
    """A frame chosen for human correction, and why.

    Attributes:
        clip_id: Clip id.
        frame: Frame index.
        priority: Higher first.
        reasons: Human-readable reasons (verdicts, low confidence, ...); never empty.
    """

    clip_id: str
    frame: int
    priority: float
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.reasons:
            raise ContractViolation(f"review item {self.clip_id}#{self.frame} needs a reason")
        if self.priority < 0 or self.frame < 0:
            raise ContractViolation(f"invalid review item {self.clip_id}#{self.frame}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {
            "clip_id": self.clip_id,
            "frame": self.frame,
            "priority": round(self.priority, 4),
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewItem:
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            clip_id=str(data["clip_id"]),
            frame=int(data["frame"]),
            priority=float(data["priority"]),
            reasons=tuple(str(r) for r in data["reasons"]),
        )


@dataclass(frozen=True, kw_only=True)
class ReviewQueue:
    """Frames for the labelling tool, highest priority first.

    Attributes:
        name: Queue name.
        items: Review items; a frame appears at most once.
    """

    schema_version: ClassVar[int] = 1

    name: str
    items: tuple[ReviewItem, ...]

    def __post_init__(self) -> None:
        keys = [(i.clip_id, i.frame) for i in self.items]
        if len(set(keys)) != len(keys):
            raise ContractViolation(f"review queue {self.name!r}: a frame is queued twice")

    def to_dict(self) -> dict[str, Any]:
        """Serialize, including the schema version."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "items": [i.to_dict() for i in self.items],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewQueue:
        """Rebuild from :meth:`to_dict` output.

        Raises:
            ContractViolation: On an unknown schema version or invalid content.
        """
        if data.get("schema_version") != cls.schema_version:
            raise ContractViolation(f"review queue schema {data.get('schema_version')!r}")
        try:
            return cls(
                name=str(data["name"]), items=tuple(ReviewItem.from_dict(i) for i in data["items"])
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractViolation(f"invalid review queue: {exc!r}") from None

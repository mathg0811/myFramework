"""Person and pose guardrails (`docs/ARCHITECTURE.md` §5.7)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.guard import GUARDRAILS, GuardContext, Verdict, VerdictLevel
from visionarch.shared.core.results import DetectionsResult, KeypointsResult, Result
from visionarch.shared.ops.boxes import areas, iou_matrix


def _persons(
    result: Result, person_class: int, rule_id: str
) -> tuple[DetectionsResult | KeypointsResult, NDArray[np.bool_]]:
    """The result narrowed to a boxed kind, and its person rows (all rows of a keypoints result)."""
    if isinstance(result, KeypointsResult):
        return result, np.ones(len(result), np.bool_)
    if isinstance(result, DetectionsResult):
        return result, result.class_ids == person_class
    raise ContractViolation(f"{rule_id} cannot judge {result.kind!r}")


class PersonCap:
    """Keep the ``max_persons`` highest-scoring persons to bound top-down latency (FM-TI-03).

    Args:
        max_persons: Persons kept per observation.
        person_class: Class id of persons in detection results.
    """

    rule_id: str = "person_cap"
    applies_to: frozenset[str] = frozenset({DetectionsResult.kind, KeypointsResult.kind})

    def __init__(self, max_persons: int = 10, person_class: int = 0) -> None:
        if max_persons < 1:
            raise ConfigError("person_cap.max_persons must be >= 1")
        self.max_persons = max_persons
        self.person_class = person_class

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Drop the lowest-scoring persons beyond the cap."""
        boxed, persons = _persons(result, self.person_class, self.rule_id)
        count = int(persons.sum())
        if count <= self.max_persons:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        scores = boxed.scores if isinstance(boxed, DetectionsResult) else boxed.box_scores
        person_rows = np.flatnonzero(persons)
        ranked = person_rows[np.argsort(-scores[person_rows], kind="stable")]
        keep = ~persons
        keep[ranked[: self.max_persons]] = True
        return Verdict(
            level=VerdictLevel.FLAGGED,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"{count} persons; kept the {self.max_persons} highest-scoring",),
            refined=boxed.select(keep),
        )


class MinPersonSize:
    """Flag persons too small for reliable keypoints (FM-PE-09, VB-06); they are kept.

    Args:
        min_height: Minimum box height in pixels.
        person_class: Class id of persons in detection results.
    """

    rule_id: str = "min_person_size"
    applies_to: frozenset[str] = frozenset({DetectionsResult.kind, KeypointsResult.kind})

    def __init__(self, min_height: float = 48.0, person_class: int = 0) -> None:
        if min_height <= 0:
            raise ConfigError("min_person_size.min_height must be positive")
        self.min_height = min_height
        self.person_class = person_class

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Flag (but keep) persons below ``min_height``."""
        boxed, persons = _persons(result, self.person_class, self.rule_id)
        heights = boxed.boxes[:, 3] - boxed.boxes[:, 1]
        small = int(np.count_nonzero(persons & (heights < self.min_height)))
        if small == 0:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        return Verdict(
            level=VerdictLevel.FLAGGED,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"{small} persons shorter than {self.min_height} px: low reliability",),
        )


class KeypointConfidence:
    """Mark keypoints below ``threshold`` as unknown — never guessed (FM-PE-04, VB-01).

    Args:
        threshold: Minimum keypoint score in ``[0, 1]``.
    """

    rule_id: str = "keypoint_confidence"
    applies_to: frozenset[str] = frozenset({KeypointsResult.kind})

    def __init__(self, threshold: float = 0.3) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ConfigError("keypoint_confidence.threshold must be in [0, 1]")
        self.threshold = threshold

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Set ``valid = False`` for low-confidence keypoints."""
        if not isinstance(result, KeypointsResult):
            raise ContractViolation(f"{self.rule_id} cannot judge {result.kind!r}")
        valid = result.valid & (result.point_scores >= self.threshold)
        hidden = int(np.count_nonzero(result.valid & ~valid))
        if hidden == 0:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        refined = KeypointsResult(
            stream=result.stream,
            skeleton=result.skeleton,
            boxes=result.boxes,
            box_scores=result.box_scores,
            points=result.points,
            point_scores=result.point_scores,
            valid=valid,
        )
        return Verdict(
            level=VerdictLevel.PASS,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"marked {hidden} keypoints below {self.threshold} as unknown",),
            refined=refined,
        )


class CropOverlap:
    """Persons whose boxes overlap strongly: their keypoints may mix two people (FM-PE-08, VB-08).

    Overlap is the intersection over the *smaller* box, so a blocker half-hidden behind an attacker
    counts even when the IoU is modest. Persons are kept; the verdict tells downstream consumers
    (and review selection) which skeletons to distrust.

    Args:
        threshold: Intersection over the smaller box, in ``(0, 1]``.
        person_class: Class id of persons in detection results.
    """

    rule_id: str = "crop_overlap"
    applies_to: frozenset[str] = frozenset({DetectionsResult.kind, KeypointsResult.kind})

    def __init__(self, threshold: float = 0.6, person_class: int = 0) -> None:
        if not 0 < threshold <= 1:
            raise ConfigError("crop_overlap.threshold must be in (0, 1]")
        self.threshold = threshold
        self.person_class = person_class

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Flag pairs of persons that overlap beyond the threshold."""
        boxed, persons = _persons(result, self.person_class, self.rule_id)
        rows = np.flatnonzero(persons)
        if len(rows) < 2:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        boxes = boxed.boxes[rows]
        size = areas(boxes)
        iou = iou_matrix(boxes, boxes)
        # inter = iou * union and union = a + b - inter, so inter = iou (a + b) / (1 + iou)
        inter = iou * (size[:, None] + size[None, :]) / (1.0 + iou)
        smaller = np.maximum(np.minimum(size[:, None], size[None, :]), 1e-9)
        overlap = np.triu(inter / smaller, k=1)
        pairs = [
            (int(rows[i]), int(rows[j]))
            for i, j in zip(*np.nonzero(overlap > self.threshold), strict=True)
        ]
        if not pairs:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        return Verdict(
            level=VerdictLevel.FLAGGED,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"persons {pairs} overlap more than {self.threshold:.0%} of the smaller box",),
        )


GUARDRAILS.add(PersonCap.rule_id, PersonCap)
GUARDRAILS.add(MinPersonSize.rule_id, MinPersonSize)
GUARDRAILS.add(KeypointConfidence.rule_id, KeypointConfidence)
GUARDRAILS.add(CropOverlap.rule_id, CropOverlap)

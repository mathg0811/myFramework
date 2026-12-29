"""Generic detection guardrails (`docs/ARCHITECTURE.md` §5.7)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.guard import GUARDRAILS, GuardContext, Verdict, VerdictLevel
from visionarch.shared.core.results import DetectionsResult, KeypointsResult, Result
from visionarch.shared.ops.boxes import clip_to_frame, nms


class ConfidenceFloor:
    """Drop detections (or keypoint instances) whose score is below ``threshold`` (FM-PE-01).

    Refines the result and reports how many items were removed; the result itself is never rejected,
    because "nothing confident enough" is a valid outcome.

    Args:
        threshold: Minimum score in ``[0, 1]``.
    """

    rule_id: str = "confidence_floor"
    applies_to: frozenset[str] = frozenset({DetectionsResult.kind, KeypointsResult.kind})

    def __init__(self, threshold: float = 0.3) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ConfigError(f"confidence_floor.threshold must be in [0, 1], got {threshold}")
        self.threshold = threshold

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Remove low-confidence items."""
        if isinstance(result, DetectionsResult):
            scores = result.scores
        elif isinstance(result, KeypointsResult):
            scores = result.box_scores
        else:
            raise ContractViolation(f"{self.rule_id} cannot judge {result.kind!r}")
        keep = scores >= self.threshold
        removed = int(np.count_nonzero(~keep))
        if removed == 0:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        return Verdict(
            level=VerdictLevel.PASS,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"removed {removed} of {len(scores)} below {self.threshold}",),
            refined=result.select(keep),
        )


GUARDRAILS.add(ConfidenceFloor.rule_id, ConfidenceFloor)


def _rebuild(
    result: DetectionsResult | KeypointsResult,
    index: NDArray[np.intp],
    boxes: NDArray[np.float32] | None = None,
) -> DetectionsResult | KeypointsResult:
    """Subset ``result`` by ``index``, optionally replacing the boxes of the kept rows."""
    subset = result.select(index)
    if boxes is None:
        return subset
    if isinstance(subset, DetectionsResult):
        return DetectionsResult(
            stream=subset.stream,
            boxes=boxes,
            scores=subset.scores,
            class_ids=subset.class_ids,
            labels=subset.labels,
        )
    return KeypointsResult(
        stream=subset.stream,
        skeleton=subset.skeleton,
        boxes=boxes,
        box_scores=subset.box_scores,
        points=subset.points,
        point_scores=subset.point_scores,
        valid=subset.valid,
    )


def _boxed(result: Result, rule_id: str) -> DetectionsResult | KeypointsResult:
    if not isinstance(result, DetectionsResult | KeypointsResult):
        raise ContractViolation(f"{rule_id} cannot judge {result.kind!r}")
    return result


def _scores(result: DetectionsResult | KeypointsResult) -> NDArray[np.float32]:
    return result.scores if isinstance(result, DetectionsResult) else result.box_scores


class GeometrySanity:
    """Remove geometrically implausible boxes; clip the rest to the frame (FM-PE-01, FM-PE-03).

    Removed: inverted boxes, boxes entirely outside the frame, boxes smaller than ``min_size`` after
    clipping, aspect ratios beyond ``max_aspect_ratio``, and near-duplicates (same class, IoU above
    ``duplicate_iou``; the higher score is kept). Removals are ``FLAGGED``; clipping alone is
    ``PASS``.

    Args:
        min_size: Minimum width and height in pixels after clipping.
        max_aspect_ratio: Maximum of width / height and height / width.
        duplicate_iou: IoU above which two boxes of one class are duplicates.
        clip: Clip partially outside boxes to the frame.
    """

    rule_id: str = "geometry_sanity"
    applies_to: frozenset[str] = frozenset({DetectionsResult.kind, KeypointsResult.kind})

    def __init__(
        self,
        *,
        min_size: float = 2.0,
        max_aspect_ratio: float = 8.0,
        duplicate_iou: float = 0.9,
        clip: bool = True,
    ) -> None:
        if min_size <= 0 or max_aspect_ratio < 1 or not 0 < duplicate_iou <= 1:
            raise ConfigError(
                "geometry_sanity: invalid min_size, max_aspect_ratio, or duplicate_iou"
            )
        self.min_size = min_size
        self.max_aspect_ratio = max_aspect_ratio
        self.duplicate_iou = duplicate_iou
        self.clip = clip

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Remove implausible boxes and clip the rest."""
        boxed = _boxed(result, self.rule_id)
        image = ctx.observation.image(boxed.stream)
        b = boxed.boxes
        clipped = clip_to_frame(b, image.width, image.height)
        width, height = clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1]
        inverted = (b[:, 2] < b[:, 0]) | (b[:, 3] < b[:, 1])
        outside = (
            (b[:, 2] <= 0) | (b[:, 3] <= 0) | (b[:, 0] >= image.width) | (b[:, 1] >= image.height)
        )
        tiny = ~inverted & ~outside & ((width < self.min_size) | (height < self.min_size))
        sane = ~(inverted | outside | tiny)
        ratio = np.ones(len(b))
        ratio[sane] = np.maximum(width[sane] / height[sane], height[sane] / width[sane])
        extreme = sane & (ratio > self.max_aspect_ratio)
        candidates = np.flatnonzero(sane & ~extreme)
        classes = boxed.class_ids[candidates] if isinstance(boxed, DetectionsResult) else None
        kept = candidates[
            nms(clipped[candidates], _scores(boxed)[candidates], self.duplicate_iou, classes)
        ]
        kept.sort()
        counts = {
            "inverted": int(inverted.sum()),
            "outside the frame": int(outside.sum()),
            f"smaller than {self.min_size} px": int(tiny.sum()),
            f"aspect ratio above {self.max_aspect_ratio}": int(extreme.sum()),
            "near-duplicates": int(len(candidates) - len(kept)),
        }
        reasons = [f"removed {n} {what}" for what, n in counts.items() if n]
        moved = int(np.count_nonzero(np.any(clipped[kept] != b[kept], axis=1))) if self.clip else 0
        if moved:
            reasons.append(f"clipped {moved} to the frame")
        if not reasons:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        refined = _rebuild(boxed, kept, clipped[kept] if self.clip else None)
        level = VerdictLevel.FLAGGED if len(kept) < len(b) else VerdictLevel.PASS
        return Verdict(
            level=level,
            rule_id=self.rule_id,
            output=output,
            reasons=tuple(reasons),
            refined=refined,
        )


class ClassAllowlist:
    """Keep only detections of the listed classes (FM-PE-01: out-of-domain classes).

    Args:
        classes: Allowed class ids.
    """

    rule_id: str = "class_allowlist"
    applies_to: frozenset[str] = frozenset({DetectionsResult.kind})

    def __init__(self, classes: list[int]) -> None:
        if not classes:
            raise ConfigError("class_allowlist needs at least one class")
        self.classes = np.asarray(sorted(set(classes)), np.int32)

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Drop detections of other classes."""
        if not isinstance(result, DetectionsResult):
            raise ContractViolation(f"{self.rule_id} cannot judge {result.kind!r}")
        keep = np.isin(result.class_ids, self.classes)
        removed = int(np.count_nonzero(~keep))
        if removed == 0:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        return Verdict(
            level=VerdictLevel.PASS,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"removed {removed} outside classes {self.classes.tolist()}",),
            refined=result.select(keep),
        )


class CountCap:
    """Flag abnormally many detections — a hallucination burst (FM-PE-01).

    Args:
        max_count: Largest plausible number of boxes per observation.
    """

    rule_id: str = "count_cap"
    applies_to: frozenset[str] = frozenset({DetectionsResult.kind, KeypointsResult.kind})

    def __init__(self, max_count: int = 100) -> None:
        if max_count < 1:
            raise ConfigError("count_cap.max_count must be >= 1")
        self.max_count = max_count

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Flag results with more than ``max_count`` boxes."""
        count = len(_boxed(result, self.rule_id))
        if count <= self.max_count:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        return Verdict(
            level=VerdictLevel.FLAGGED,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"{count} boxes exceed the plausible maximum of {self.max_count}",),
        )


GUARDRAILS.add(GeometrySanity.rule_id, GeometrySanity)
GUARDRAILS.add(ClassAllowlist.rule_id, ClassAllowlist)
GUARDRAILS.add(CountCap.rule_id, CountCap)

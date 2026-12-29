"""Temporal pose-physics guardrails (FM-PE-04/05/06/07/08, VB-01/02/03; ARCHITECTURE §5.7).

Each rule compares a keypoints result with the latest accepted result of the same output in the
history. People are associated by box IoU (no tracker yet: FM-PE-10), and velocities use the
observation timestamps (P3). Distances are normalized by the person's box height, so bounds hold
for near and far players alike.

These rules work in 2D image space. Joint-angle limits are deliberately absent: in a 2D projection
almost any angle is reachable by a valid 3D pose, so they would raise false alarms (D-043).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.guard import GUARDRAILS, GuardContext, Verdict, VerdictLevel
from visionarch.shared.core.results import KeypointsResult, Result
from visionarch.shared.core.skeletons import SKELETONS, Skeleton
from visionarch.shared.ops.boxes import iou_matrix

Action = Literal["flag", "unknown"]


@dataclass(frozen=True)
class Previous:
    """The latest earlier result of the same output and how long ago it was."""

    result: KeypointsResult
    dt_s: float


def previous_keypoints(ctx: GuardContext, output: str, max_gap_s: float) -> Previous | None:
    """Latest history entry holding ``output`` as keypoints, if it is recent enough."""
    for entry in reversed(ctx.history):
        result = entry.prediction.get(output)
        if isinstance(result, KeypointsResult):
            dt = ctx.observation.t.seconds_since(entry.t)
            return Previous(result, dt) if 0 < dt <= max_gap_s else None
    return None


def associate(
    previous: KeypointsResult, current: KeypointsResult, min_iou: float = 0.3
) -> list[tuple[int, int]]:
    """``(previous index, current index)`` pairs: greedy by box IoU, each person used once."""
    if len(previous) == 0 or len(current) == 0:
        return []
    iou = iou_matrix(previous.boxes, current.boxes)
    pairs: list[tuple[int, int]] = []
    for flat in np.argsort(-iou, axis=None, kind="stable"):
        p, c = divmod(int(flat), iou.shape[1])
        if iou[p, c] < min_iou:
            break
        if all(p != a and c != b for a, b in pairs):
            pairs.append((p, c))
    return pairs


def _heights(result: KeypointsResult) -> NDArray[np.float64]:
    return np.maximum(result.boxes[:, 3].astype(np.float64) - result.boxes[:, 1], 1.0)


def _check_kind(result: Result, rule_id: str) -> KeypointsResult:
    if not isinstance(result, KeypointsResult):
        raise ContractViolation(f"{rule_id} cannot judge {result.kind!r}")
    return result


def _with_valid(result: KeypointsResult, valid: NDArray[np.bool_]) -> KeypointsResult:
    return KeypointsResult(
        stream=result.stream,
        skeleton=result.skeleton,
        boxes=result.boxes,
        box_scores=result.box_scores,
        points=np.where(valid[..., None], result.points, 0.0).astype(np.float32),
        point_scores=np.where(valid, result.point_scores, 0.0).astype(np.float32),
        valid=valid,
    )


class TemporalSmoothness:
    """Keypoints moving faster than a body can (FM-PE-07, VB-02).

    Speed is measured in body heights (box height) per second between the previous accepted frame
    and this one. An elite spike moves the wrist at about 20 m/s, roughly 10 heights/s, so the
    default bound of 15 leaves headroom while a keypoint jumping across the body in one frame at
    25 fps (≥ 25 heights/s) is caught.

    Args:
        max_speed: Bound in box heights per second.
        max_gap_s: Ignore history older than this (people may have moved arbitrarily).
        action: ``flag`` keeps the keypoints; ``unknown`` marks offending keypoints invalid.
        min_iou: Box IoU needed to treat two detections as the same person.
    """

    rule_id: str = "temporal_smoothness"
    applies_to: frozenset[str] = frozenset({KeypointsResult.kind})

    def __init__(
        self,
        max_speed: float = 15.0,
        max_gap_s: float = 0.25,
        action: Action = "flag",
        min_iou: float = 0.3,
    ) -> None:
        if max_speed <= 0 or max_gap_s <= 0 or action not in ("flag", "unknown"):
            raise ConfigError("temporal_smoothness: invalid max_speed, max_gap_s, or action")
        self.max_speed, self.max_gap_s, self.action, self.min_iou = (
            max_speed,
            max_gap_s,
            action,
            min_iou,
        )

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Flag (or hide) keypoints above the speed bound."""
        current = _check_kind(result, self.rule_id)
        previous = previous_keypoints(ctx, output, self.max_gap_s)
        if previous is None:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        skeleton = SKELETONS.get(current.skeleton)
        heights = _heights(current)
        offending = np.zeros_like(current.valid)
        reasons: list[str] = []
        for p, c in associate(previous.result, current, self.min_iou):
            both = previous.result.valid[p] & current.valid[c]
            distance = np.linalg.norm(
                current.points[c].astype(np.float64) - previous.result.points[p], axis=-1
            )
            speed = distance / heights[c] / previous.dt_s
            fast = both & (speed > self.max_speed)
            if fast.any():
                offending[c] |= fast
                worst = int(np.argmax(np.where(fast, speed, 0)))
                reasons.append(
                    f"person {c}: {int(fast.sum())} keypoint(s) too fast, "
                    f"{skeleton.keypoints[worst]} {speed[worst]:.1f} heights/s "
                    f"(> {self.max_speed})"
                )
        if not reasons:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        refined = (
            _with_valid(current, current.valid & ~offending) if self.action == "unknown" else None
        )
        return Verdict(
            level=VerdictLevel.FLAGGED,
            rule_id=self.rule_id,
            output=output,
            reasons=tuple(reasons),
            refined=refined,
        )


def _mirror_index(skeleton: Skeleton) -> NDArray[np.intp]:
    mirror = np.arange(skeleton.num_keypoints)
    for a, b in skeleton.flip_pairs:
        mirror[a], mirror[b] = b, a
    return mirror


def _homologous_bones(skeleton: Skeleton) -> list[tuple[int, int]]:
    """Pairs of edge indices that are each other's mirror image (left vs right bones)."""
    mirror = _mirror_index(skeleton)
    index = {frozenset(e): i for i, e in enumerate(skeleton.edges)}
    pairs = []
    for i, (a, b) in enumerate(skeleton.edges):
        j = index.get(frozenset((int(mirror[a]), int(mirror[b]))))
        if j is not None and i < j:
            pairs.append((i, j))
    return pairs


class BoneLengthConsistency:
    """Bone lengths that jump between frames or differ left vs right (FM-PE-04/05/08, VB-01).

    Two checks, both on bones whose two keypoints are valid:

    - **temporal**: the length ratio to the same bone in the previous frame exceeds
      ``max_change`` (rotation foreshortens bones, but not by half within a frame or two);
    - **symmetry**: a left bone and its right counterpart differ by more than
      ``max_asymmetry`` (generous, because foreshortening is legitimate).

    Bones shorter than ``min_length`` x box height are ignored (ratios of tiny lengths are
    noise).
    Only flags: which keypoint of a stretched bone is wrong cannot be told from lengths alone.

    Args:
        max_change: Bound on the frame-to-frame length ratio (≥ 1).
        max_asymmetry: Bound on the left/right length ratio (≥ 1).
        min_length: Minimum bone length as a fraction of box height.
        max_gap_s: Ignore history older than this.
        min_iou: Box IoU needed to treat two detections as the same person.
    """

    rule_id: str = "bone_length_consistency"
    applies_to: frozenset[str] = frozenset({KeypointsResult.kind})

    def __init__(
        self,
        max_change: float = 1.6,
        max_asymmetry: float = 2.5,
        min_length: float = 0.05,
        max_gap_s: float = 0.25,
        min_iou: float = 0.3,
    ) -> None:
        if max_change < 1 or max_asymmetry < 1 or not 0 <= min_length < 1 or max_gap_s <= 0:
            raise ConfigError(
                "bone_length_consistency: ratios must be >= 1, min_length in [0, 1), max_gap_s > 0"
            )
        self.max_change, self.max_asymmetry = max_change, max_asymmetry
        self.min_length, self.max_gap_s, self.min_iou = min_length, max_gap_s, min_iou

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Flag persons with inconsistent bone lengths."""
        current = _check_kind(result, self.rule_id)
        skeleton = SKELETONS.get(current.skeleton)
        edges = np.asarray(skeleton.edges, np.intp)
        lengths, usable = self._bones(current, edges)
        reasons: list[str] = []
        for i, j in _homologous_bones(skeleton):
            for person in np.flatnonzero(usable[:, i] & usable[:, j]):
                a, b = lengths[person, i], lengths[person, j]
                ratio = float(max(a, b) / min(a, b))
                if ratio > self.max_asymmetry:
                    reasons.append(
                        f"person {person}: {_bone_name(skeleton, edges[i])} vs "
                        f"{_bone_name(skeleton, edges[j])} differ {ratio:.1f}x"
                    )
        previous = previous_keypoints(ctx, output, self.max_gap_s)
        if previous is not None:
            before, usable_before = self._bones(previous.result, edges)
            for p, c in associate(previous.result, current, self.min_iou):
                both = usable[c] & usable_before[p]
                change = np.ones(len(edges))
                change[both] = lengths[c, both] / before[p, both]
                change = np.maximum(change, 1 / change)
                worst = int(np.argmax(change))
                if change[worst] > self.max_change:
                    reasons.append(
                        f"person {c}: {_bone_name(skeleton, edges[worst])} changed "
                        f"{change[worst]:.1f}x in {previous.dt_s * 1e3:.0f} ms"
                    )
        if not reasons:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        return Verdict(
            level=VerdictLevel.FLAGGED, rule_id=self.rule_id, output=output, reasons=tuple(reasons)
        )

    def _bones(
        self, result: KeypointsResult, edges: NDArray[np.intp]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        points = result.points.astype(np.float64)
        lengths = np.linalg.norm(points[:, edges[:, 0]] - points[:, edges[:, 1]], axis=-1)
        valid = result.valid[:, edges[:, 0]] & result.valid[:, edges[:, 1]]
        long_enough = lengths >= self.min_length * _heights(result)[:, None]
        return lengths, valid & long_enough & (lengths > 0)


def _relative(result: KeypointsResult, person: int) -> NDArray[np.float64]:
    """Keypoints relative to the box centre, in box heights."""
    box = result.boxes[person].astype(np.float64)
    centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    relative: NDArray[np.float64] = (result.points[person].astype(np.float64) - centre) / max(
        box[3] - box[1], 1.0
    )
    return relative


def _bone_name(skeleton: Skeleton, edge: NDArray[np.intp]) -> str:
    return f"{skeleton.keypoints[int(edge[0])]}-{skeleton.keypoints[int(edge[1])]}"


class LeftRightSwap:
    """Left and right limbs exchanged between frames (FM-PE-06, VB-03).

    For each person matched to the previous frame, the distance of the left/right keypoints to
    their previous positions — relative to the box centre, in box heights, so the person's own
    motion does not mask a swap — is compared with the distance after mirroring this frame's
    assignment. If mirroring is much closer (``ratio``) and the direct assignment is clearly off
    (``min_offset`` x box height on average), the person's left/right keypoints are swapped back
    (``action: swap``) or only flagged.

    Args:
        ratio: Mirrored cost must be below ``ratio`` x direct cost.
        min_offset: Mean direct displacement, in box heights, needed before a swap is considered.
        action: ``swap`` (repair) or ``flag``.
        max_gap_s: Ignore history older than this.
        min_iou: Box IoU needed to treat two detections as the same person.
    """

    rule_id: str = "lr_swap_check"
    applies_to: frozenset[str] = frozenset({KeypointsResult.kind})

    def __init__(
        self,
        ratio: float = 0.5,
        min_offset: float = 0.05,
        action: Literal["swap", "flag"] = "swap",
        max_gap_s: float = 0.25,
        min_iou: float = 0.3,
    ) -> None:
        if not 0 < ratio < 1 or min_offset < 0 or action not in ("swap", "flag"):
            raise ConfigError("lr_swap_check: ratio in (0, 1), min_offset >= 0, action swap|flag")
        self.ratio, self.min_offset, self.action = ratio, min_offset, action
        self.max_gap_s, self.min_iou = max_gap_s, min_iou

    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
        """Detect (and repair) left/right swaps."""
        current = _check_kind(result, self.rule_id)
        previous = previous_keypoints(ctx, output, self.max_gap_s)
        skeleton = SKELETONS.get(current.skeleton)
        if previous is None or not skeleton.flip_pairs:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        mirror = _mirror_index(skeleton)
        sided = np.array(sorted({i for pair in skeleton.flip_pairs for i in pair}), np.intp)
        swapped: list[int] = []
        for p, c in associate(previous.result, current, self.min_iou):
            # in box-relative units, so the person's own motion and scale change do not mask a swap
            before = _relative(previous.result, p)
            now = _relative(current, c)
            valid_direct = previous.result.valid[p, sided] & current.valid[c, sided]
            valid_mirror = previous.result.valid[p, sided] & current.valid[c, mirror[sided]]
            usable = valid_direct & valid_mirror
            if usable.sum() < 2:
                continue
            direct = np.linalg.norm(now[sided] - before[sided], axis=-1)[usable].mean()
            mirrored = np.linalg.norm(now[mirror[sided]] - before[sided], axis=-1)[usable].mean()
            if direct > self.min_offset and mirrored < self.ratio * direct:
                swapped.append(c)
        if not swapped:
            return Verdict(level=VerdictLevel.PASS, rule_id=self.rule_id, output=output)
        refined = None
        if self.action == "swap":
            order = np.tile(np.arange(skeleton.num_keypoints), (len(current), 1))
            order[swapped] = mirror
            rows = np.arange(len(current))[:, None]
            refined = KeypointsResult(
                stream=current.stream,
                skeleton=current.skeleton,
                boxes=current.boxes,
                box_scores=current.box_scores,
                points=current.points[rows, order],
                point_scores=current.point_scores[rows, order],
                valid=current.valid[rows, order],
            )
        verb = "swapped back" if self.action == "swap" else "flagged"
        return Verdict(
            level=VerdictLevel.FLAGGED,
            rule_id=self.rule_id,
            output=output,
            reasons=(f"left/right exchanged for person(s) {swapped}; {verb}",),
            refined=refined,
        )


GUARDRAILS.add(TemporalSmoothness.rule_id, TemporalSmoothness)
GUARDRAILS.add(BoneLengthConsistency.rule_id, BoneLengthConsistency)
GUARDRAILS.add(LeftRightSwap.rule_id, LeftRightSwap)

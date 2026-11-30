"""Generic detection guardrails (`docs/ARCHITECTURE.md` §5.7)."""

from __future__ import annotations

import numpy as np

from visionarch.core.errors import ConfigError, ContractViolation
from visionarch.core.guard import GUARDRAILS, GuardContext, Verdict, VerdictLevel
from visionarch.core.results import DetectionsResult, KeypointsResult, Result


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

"""Merging the same head of several models. The spread between them becomes the uncertainty."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from visionarch.shared.errors import InvalidInputError
from visionarch.shared.ops.boxes import iou_matrix, nms
from visionarch.shared.types import Array, Head, Uncertainty


class MeanValues:
    """Mean of heads of equal shape; standard deviation as disagreement."""

    def __init__(self, array: str = "values") -> None:
        self._array = array

    def combine(self, heads: tuple[Head, ...]) -> Head:
        """Average the one array."""
        shapes = {head.arrays[self._array].shape for head in heads}
        if len(shapes) != 1:
            raise InvalidInputError(f"cannot average shapes {sorted(shapes)}")
        stack = np.stack([head.arrays[self._array] for head in heads])
        spread = Uncertainty("disagreement", stack.std(axis=0))
        return replace(heads[0], arrays={self._array: stack.mean(axis=0)}, uncertainty=spread)


class MergeBoxes:
    """Boxes that overlap across models become one; the uncertainty is the share that missed it.

    Position and score are means weighted by score. The score is divided by all models, so a box
    that only one model sees gets a low score.
    """

    def __init__(self, iou: float = 0.55) -> None:
        self._iou = iou

    def combine(self, heads: tuple[Head, ...]) -> Head:
        """Group the boxes around the best one of each place and class."""
        boxes = np.concatenate([head.arrays["xyxy_px"] for head in heads]).astype(np.float64)
        scores = np.concatenate([head.arrays["score"] for head in heads]).astype(np.float64)
        kinds = np.concatenate([head.arrays["class_id"] for head in heads])
        owner = np.concatenate([np.full(len(h.arrays["score"]), i) for i, h in enumerate(heads)])
        best = nms(boxes, scores, self._iou, kinds)
        near = iou_matrix(boxes[best], boxes) > self._iou
        near &= kinds[best][:, None] == kinds[None]
        near[np.arange(len(best)), best] = True
        merged, total, missed = [], [], []
        for row in near:
            seen = len(set(owner[row]))
            merged.append(np.average(boxes[row], axis=0, weights=scores[row] + 1e-9))
            total.append(sum(scores[row & (owner == i)].max(initial=0) for i in range(len(heads))))
            missed.append(1 - seen / len(heads))
        arrays: dict[str, Array] = {
            "xyxy_px": np.array(merged, np.float32).reshape(-1, 4),
            "score": np.array(total, np.float32) / len(heads),
            "class_id": kinds[best],
        }
        spread = Uncertainty("disagreement", np.array(missed, np.float32))
        return replace(heads[0], arrays=arrays, uncertainty=spread)

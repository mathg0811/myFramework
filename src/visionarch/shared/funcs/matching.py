"""Pairing the boxes of two lists by overlap."""

from __future__ import annotations

import numpy as np

from visionarch.shared.errors import InvalidInputError
from visionarch.shared.ops.boxes import iou_matrix
from visionarch.shared.types import Array


def match_boxes(boxes: Array, kinds: Array, others: Array, other_kinds: Array, iou: float) -> Array:
    """Rows of (index, index of the other list): same class, best overlap first, each used once."""
    if not iou > 0:
        raise InvalidInputError(f"the overlap must be > 0, got {iou}")
    pairs: list[tuple[int, int]] = []
    if len(boxes) and len(others):
        overlap = iou_matrix(boxes, others)
        overlap[np.asarray(kinds)[:, None] != np.asarray(other_kinds)[None]] = 0
        while overlap.max() >= iou:
            row, column = np.unravel_index(np.argmax(overlap), overlap.shape)
            pairs.append((int(row), int(column)))
            overlap[row], overlap[:, column] = 0, 0
    return np.array(pairs, np.int64).reshape(-1, 2)

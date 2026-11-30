"""Box geometry on ``(N, 4)`` ``x1, y1, x2, y2`` arrays, vectorized (ER-6)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Boxes = NDArray[np.floating]


def areas(boxes: Boxes) -> NDArray[np.float64]:
    """Box areas; inverted boxes have zero area."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    widths = np.clip(b[:, 2] - b[:, 0], 0, None)
    heights = np.clip(b[:, 3] - b[:, 1], 0, None)
    result: NDArray[np.float64] = widths * heights
    return result


def iou_matrix(a: Boxes, b: Boxes) -> NDArray[np.float64]:
    """Pairwise intersection over union, ``(len(a), len(b))``."""
    a64 = np.asarray(a, np.float64).reshape(-1, 4)
    b64 = np.asarray(b, np.float64).reshape(-1, 4)
    x1 = np.maximum(a64[:, None, 0], b64[None, :, 0])
    y1 = np.maximum(a64[:, None, 1], b64[None, :, 1])
    x2 = np.minimum(a64[:, None, 2], b64[None, :, 2])
    y2 = np.minimum(a64[:, None, 3], b64[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = areas(a64)[:, None] + areas(b64)[None, :] - inter
    iou: NDArray[np.float64] = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return iou


def nms(
    boxes: Boxes,
    scores: NDArray[np.floating],
    iou_threshold: float,
    classes: NDArray[np.integer] | None = None,
) -> NDArray[np.intp]:
    """Greedy non-maximum suppression; returns kept indices in descending score order.

    With ``classes``, boxes of different classes never suppress each other (class offset trick).
    """
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    if b.shape[0] == 0:
        return np.zeros(0, np.intp)
    if classes is not None:
        offset = (np.asarray(classes, np.float64) * (np.abs(b).max() + 1.0))[:, None]
        b = b + offset
    order = np.argsort(-np.asarray(scores, np.float64), kind="stable")
    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        if order.size == 1:
            break
        overlap = iou_matrix(b[best : best + 1], b[order[1:]])[0]
        order = order[1:][overlap <= iou_threshold]
    return np.asarray(keep, np.intp)


def clip_to_frame(boxes: Boxes, width: float, height: float) -> NDArray[np.float32]:
    """Clamp boxes to ``[0, width] x [0, height]``."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, width)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, height)
    return b

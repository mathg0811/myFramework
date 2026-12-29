"""Tracks boxes by overlap. A general analyzer; it uses shared types only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from visionarch.shared.ops.boxes import iou_matrix
from visionarch.shared.types import Array, Event, Head, Step, Timestamp


@dataclass(frozen=True, slots=True, eq=False)
class _Track:
    number: int
    box: Array
    kind: int
    began: Timestamp
    seen: Timestamp


class IouTracker:
    """Gives every box a ``track_id``. A track ends when it was not seen for ``max_gap_s``."""

    analyzer_id = "iou_tracker"

    def __init__(self, head: str, iou: float = 0.3, max_gap_s: float = 0.5) -> None:
        self._head, self._iou, self._max_gap_s = head, iou, max_gap_s
        self.needs, self.gives = (head,), (f"{head}_tracks",)

    def start(self) -> object:
        """No tracks; the first number is 1."""
        return ((), 1)

    def update(
        self, step: Step, values: Mapping[str, Head], memory: object
    ) -> tuple[object, Mapping[str, Head], tuple[Event, ...]]:
        """Match greedily, best overlap first; only boxes of the same class match."""
        assert isinstance(memory, tuple)
        tracks: tuple[_Track, ...] = memory[0]
        number: int = memory[1]
        now = step.observation.t
        gone = tuple(t for t in tracks if now.seconds_since(t.seen) > self._max_gap_s)
        alive = [t for t in tracks if now.seconds_since(t.seen) <= self._max_gap_s]
        head = values[self._head]
        boxes, kinds = head.arrays["xyxy_px"], head.arrays["class_id"]
        ids = np.zeros(len(boxes), np.int64)
        if alive and len(boxes):
            overlap = iou_matrix(np.stack([t.box for t in alive]), boxes)
            overlap[np.array([t.kind for t in alive])[:, None] != kinds[None]] = 0
            while overlap.max() >= self._iou:
                row, column = np.unravel_index(np.argmax(overlap), overlap.shape)
                ids[column] = alive[row].number
                alive[row] = replace(alive[row], box=boxes[column], seen=now)
                overlap[row], overlap[:, column] = 0, 0
        for column in np.flatnonzero(ids == 0):
            alive.append(_Track(number, boxes[column], int(kinds[column]), now, now))
            ids[column], number = number, number + 1
        tracked = replace(head, arrays={**head.arrays, "track_id": ids})
        return (tuple(alive), number), {self.gives[0]: tracked}, self._ended(gone)

    def finish(self, memory: object) -> tuple[Event, ...]:
        """Every track that is still open ends."""
        assert isinstance(memory, tuple)
        return self._ended(memory[0])

    def _ended(self, tracks: tuple[_Track, ...]) -> tuple[Event, ...]:
        return tuple(
            Event(
                "track",
                t.began,
                t.seen,
                subject=f"{self._head}:{t.number}",
                values={"class_id": float(t.kind), "duration_s": t.seen.seconds_since(t.began)},
            )
            for t in tracks
        )

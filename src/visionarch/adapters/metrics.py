"""Accuracy metrics through pycocotools, and counters of a run."""

from __future__ import annotations

import contextlib
import io
from collections import deque
from collections.abc import Mapping
from threading import Lock
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from visionarch.shared.types import Case, Head

KEPT_DURATIONS = 10_000


class CocoBoxes:
    """COCO average precision of one head of boxes."""

    def __init__(self, head: str) -> None:
        self._head = head

    def compute(self, cases: tuple[Case, ...]) -> dict[str, float]:
        """AP over IoU 0.50 to 0.95, AP at 0.50, and recall with at most 100 boxes."""
        truths: list[dict[str, Any]] = []
        found: list[dict[str, Any]] = []
        for image, case in enumerate(cases):
            if self._head in case.truth:
                truths += _rows(image, case.truth[self._head])
            if case.prediction is not None and self._head in case.prediction.heads:
                found += _rows(image, case.prediction.heads[self._head])
        for number, row in enumerate(truths, start=1):
            row["id"] = number
        names = [f"{self._head}/ap", f"{self._head}/ap50", f"{self._head}/recall"]
        if not truths:
            return {}  # not measured; a gate on this metric then rejects
        if not found:
            return dict.fromkeys(names, 0.0)
        with contextlib.redirect_stdout(io.StringIO()):  # the library prints its tables
            truth = COCO()
            kinds = sorted({row["category_id"] for row in truths})
            truth.dataset = {
                "info": {},
                "images": [{"id": i} for i in range(len(cases))],
                "categories": [{"id": kind} for kind in kinds],
                "annotations": truths,
            }
            truth.createIndex()
            result = COCOeval(truth, truth.loadRes(found), "bbox")
            result.evaluate()
            result.accumulate()
            result.summarize()
        return dict(zip(names, (float(result.stats[i]) for i in (0, 1, 8)), strict=True))


def _rows(image: int, head: Head) -> list[dict[str, Any]]:
    boxes = np.asarray(head.arrays["xyxy_px"], np.float64)
    sizes = boxes[:, 2:] - boxes[:, :2]
    areas = head.arrays.get("area", sizes.prod(axis=1))
    crowds = head.arrays.get("crowd", np.zeros(len(boxes), np.int64))
    return [
        {
            "image_id": image,
            "category_id": int(head.arrays["class_id"][i]) + 1,
            "bbox": [*boxes[i, :2].tolist(), *sizes[i].tolist()],
            "score": float(head.arrays["score"][i]),
            "area": float(areas[i]),
            "iscrowd": int(crowds[i]),
        }
        for i in range(len(boxes))
    ]


class ClassAccuracy:
    """Share of rows whose best class is the true one; a missed prediction counts as wrong."""

    def __init__(self, head: str) -> None:
        self._head = head

    def compute(self, cases: tuple[Case, ...]) -> dict[str, float]:
        """One number, or nothing when no case is labelled."""
        right, total = 0, 0
        for case in cases:
            if self._head not in case.truth:
                continue
            wanted = case.truth[self._head].arrays["score"].argmax(axis=1)
            total += len(wanted)
            if case.prediction is not None and self._head in case.prediction.heads:
                found = case.prediction.heads[self._head].arrays["score"].argmax(axis=1)
                right += int((found == wanted).sum())
        return {f"{self._head}/accuracy": right / total} if total else {}


class RunMetrics:
    """Counters, and the latest durations of a run; memory stays bounded in a long one.

    Safe to share between threads, as in a server.
    """

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.seconds: dict[str, deque[float]] = {}
        self._lock = Lock()

    def count(self, name: str, labels: Mapping[str, str]) -> None:
        """Add one under ``name{label=value}``."""
        inner = ",".join(f"{key}={value}" for key, value in sorted(labels.items()))
        key = f"{name}{{{inner}}}" if inner else name
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + 1

    def time(self, name: str, seconds: float) -> None:
        """Keep a duration."""
        with self._lock:
            self.seconds.setdefault(name, deque(maxlen=KEPT_DURATIONS)).append(seconds)

    def summary(self) -> dict[str, object]:
        """Counts, and median and 99th percentile of the durations in milliseconds."""
        with self._lock:
            counts = dict(self.counts)
            seconds = {name: tuple(values) for name, values in self.seconds.items()}
        times = {
            name: {
                "p50_ms": round(float(np.percentile(values, 50)) * 1e3, 3),
                "p99_ms": round(float(np.percentile(values, 99)) * 1e3, 3),
            }
            for name, values in seconds.items()
        }
        return {"counts": dict(sorted(counts.items())), "seconds": times}

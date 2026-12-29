"""Keypoint accuracy: Object Keypoint Similarity, COCO-style average precision, and PCK.

Semantics follow the COCO keypoint evaluation (``pycocotools.cocoeval``) where it applies:

- OKS between a prediction and a truth instance averages ``exp(-d² / (2 s² k²))`` over the truth's
  visible keypoints, with ``s²`` the instance area and ``k = 2 sigma`` per keypoint;
- predictions are matched greedily in descending score order, each to the unmatched truth with the
  highest OKS at or above the threshold;
- AP is the mean over OKS thresholds 0.50:0.05:0.95 of the 101-point interpolated precision.

Differences, stated so numbers are not compared blindly with published COCO AP: the instance area is
the box area (COCO uses the segmentation area), truth instances without visible keypoints are
dropped (COCO marks them crowd / ignore), and there is no per-image detection cap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ContractViolation
from visionarch.shared.core.results import KeypointsResult
from visionarch.shared.core.skeletons import SKELETONS
from visionarch.shared.ops.boxes import areas

OKS_THRESHOLDS: tuple[float, ...] = tuple(np.round(np.arange(0.5, 0.951, 0.05), 2).tolist())
_EPS = np.spacing(1)


@dataclass(frozen=True, slots=True)
class PoseTruth:
    """Reference keypoints of G instances on one image.

    Attributes:
        points: ``(G, K, 2)`` pixel coordinates.
        visible: ``(G, K)`` — labelled keypoints; others are ignored.
        areas: ``(G,)`` instance areas in pixels² (scale of the OKS).
        boxes: ``(G, 4)`` instance boxes (PCK normalizer).
    """

    points: NDArray[np.float64]
    visible: NDArray[np.bool_]
    areas: NDArray[np.float64]
    boxes: NDArray[np.float64]

    @classmethod
    def from_keypoints(cls, result: KeypointsResult) -> PoseTruth:
        """Use a keypoint result as the reference: valid keypoints count, area = box area.

        Instances without a single valid keypoint are dropped.
        """
        keep = result.valid.any(axis=1)
        return cls(
            points=result.points[keep].astype(np.float64),
            visible=result.valid[keep],
            areas=areas(result.boxes[keep]),
            boxes=result.boxes[keep].astype(np.float64),
        )

    def __len__(self) -> int:
        return len(self.points)


def sigmas_for(skeleton: str) -> NDArray[np.float64]:
    """OKS sigmas of a registered skeleton.

    Raises:
        ContractViolation: If the skeleton has no published sigmas.
    """
    sigmas = SKELETONS.get(skeleton).oks_sigmas
    if not sigmas:
        raise ContractViolation(f"skeleton {skeleton!r} defines no OKS sigmas")
    return np.asarray(sigmas, np.float64)


def oks_matrix(
    predicted: NDArray[np.floating], truth: PoseTruth, sigmas: NDArray[np.floating]
) -> NDArray[np.float64]:
    """``(P, G)`` OKS between predicted ``(P, K, 2)`` points and the truth instances."""
    p, g = len(predicted), len(truth)
    if p == 0 or g == 0:
        return np.zeros((p, g))
    pred = np.asarray(predicted, np.float64)
    squared = ((pred[:, None] - truth.points[None]) ** 2).sum(axis=-1)  # (P, G, K)
    variances = (2.0 * np.asarray(sigmas, np.float64)) ** 2
    e = squared / variances / (truth.areas[None, :, None] + _EPS) / 2.0
    visible = truth.visible[None].astype(np.float64)
    counts = np.maximum(truth.visible.sum(axis=1), 1)[None]
    return np.asarray((np.exp(-e) * visible).sum(axis=-1) / counts, np.float64)


def greedy_match(
    scores: NDArray[np.floating], similarity: NDArray[np.floating], threshold: float
) -> list[tuple[int, int]]:
    """COCO matching: by descending score, each prediction takes the best free truth >= threshold.

    Returns:
        ``(prediction index, truth index)`` pairs.
    """
    pairs: list[tuple[int, int]] = []
    if similarity.size == 0:
        return pairs
    taken = np.zeros(similarity.shape[1], bool)
    for p in np.argsort(-np.asarray(scores), kind="stable"):
        candidates = np.where(taken, -1.0, similarity[p])
        g = int(np.argmax(candidates))
        if candidates[g] >= threshold:
            taken[g] = True
            pairs.append((int(p), g))
    return pairs


@dataclass(frozen=True, slots=True)
class PoseSample:
    """Predictions and truth for one image."""

    points: NDArray[np.floating]
    scores: NDArray[np.floating]
    truth: PoseTruth


def average_precision(
    samples: Sequence[PoseSample],
    sigmas: NDArray[np.floating],
    thresholds: Sequence[float] = OKS_THRESHOLDS,
) -> dict[str, float]:
    """COCO-style keypoint AP over ``samples``.

    Returns:
        ``{"ap": mean over thresholds, "ap50", "ap75" (when evaluated), "num_truth"}``; AP is
        ``nan`` when there is no truth instance at all.
    """
    num_truth = sum(len(s.truth) for s in samples)
    similarities = [oks_matrix(s.points, s.truth, sigmas) for s in samples]
    per_threshold: dict[float, float] = {}
    for threshold in thresholds:
        scored: list[tuple[float, bool]] = []
        for sample, similarity in zip(samples, similarities, strict=True):
            matched = {p for p, _ in greedy_match(sample.scores, similarity, threshold)}
            scored += [(float(s), i in matched) for i, s in enumerate(sample.scores)]
        per_threshold[threshold] = _interpolated_ap(scored, num_truth)
    result = {"ap": float(np.mean(list(per_threshold.values()))), "num_truth": float(num_truth)}
    for name, threshold in (("ap50", 0.5), ("ap75", 0.75)):
        if threshold in per_threshold:
            result[name] = per_threshold[threshold]
    return result


def _interpolated_ap(scored: list[tuple[float, bool]], num_truth: int) -> float:
    if num_truth == 0:
        return float("nan")
    if not scored:
        return 0.0
    order = sorted(range(len(scored)), key=lambda i: -scored[i][0])  # stable, like mergesort
    hits = np.array([scored[i][1] for i in order], np.float64)
    tp = np.cumsum(hits)
    fp = np.cumsum(1.0 - hits)
    recall = tp / num_truth
    precision = tp / np.maximum(tp + fp, _EPS)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # monotone envelope
    points = np.linspace(0.0, 1.0, 101)
    indices = np.searchsorted(recall, points, side="left")
    sampled = np.where(
        indices < len(precision), precision[np.minimum(indices, len(precision) - 1)], 0
    )
    return float(sampled.mean())


def pck(
    samples: Sequence[PoseSample],
    sigmas: NDArray[np.floating],
    alpha: float = 0.1,
) -> float:
    """Percentage of correct keypoints: within ``alpha`` x the longer side of the truth box.

    Predictions are matched to truth by OKS (any positive similarity); visible keypoints of
    unmatched truth instances count as wrong. ``nan`` when nothing is visible.
    """
    if alpha <= 0:
        raise ContractViolation(f"PCK alpha must be positive, got {alpha}")
    correct = total = 0
    for sample in samples:
        truth = sample.truth
        total += int(truth.visible.sum())
        similarity = oks_matrix(sample.points, truth, sigmas)
        for p, g in greedy_match(sample.scores, similarity, _EPS):
            box = truth.boxes[g]
            limit = alpha * max(box[2] - box[0], box[3] - box[1], 1.0)
            distance = np.linalg.norm(
                np.asarray(sample.points[p], np.float64) - truth.points[g], axis=-1
            )
            correct += int(((distance <= limit) & truth.visible[g]).sum())
    return float("nan") if total == 0 else correct / total

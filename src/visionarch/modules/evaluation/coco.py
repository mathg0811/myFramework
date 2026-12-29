"""Accuracy of keypoint predictions against a COCO keypoints annotations file.

Ground truth follows COCO: keypoints with ``v > 0`` are labelled (occluded ones included), crowd
annotations and annotations without labelled keypoints are ignored, and the OKS scale is the
annotation's ``area`` (falling back to the box area). The metric definitions and their documented
differences from pycocotools live in :mod:`visionarch.modules.evaluation.keypoints`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from visionarch.modules.evaluation.keypoints import (
    PoseSample,
    PoseTruth,
    average_precision,
    pck,
    sigmas_for,
)
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.io import ResultRecord
from visionarch.shared.core.results import KeypointsResult
from visionarch.shared.core.skeletons import SKELETONS

COCO_EVAL_KIND = "visionarch.coco_evaluation"


def load_coco_truth(path: str | Path, *, skeleton: str = "coco17") -> dict[int, PoseTruth]:
    """Image id → ground truth (images without usable annotations map to an empty truth).

    Raises:
        ConfigError: If the file is unreadable or its keypoints do not fit ``skeleton``.
    """
    file = Path(path)
    try:
        data: Any = json.loads(file.read_text(encoding="utf-8"))
        image_ids = [int(i["id"]) for i in data["images"]]
        annotations = data.get("annotations", [])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"cannot read COCO annotations {file}: {exc!r}") from exc
    k = SKELETONS.get(skeleton).num_keypoints
    grouped: dict[int, list[Mapping[str, Any]]] = {i: [] for i in image_ids}
    for ann in annotations:
        if ann.get("iscrowd") or not ann.get("num_keypoints", 1):
            continue
        if len(ann.get("keypoints", ())) != 3 * k:
            raise ConfigError(f"{file}: annotation {ann.get('id')} does not have {k} keypoints")
        grouped.setdefault(int(ann["image_id"]), []).append(ann)
    return {image_id: _truth(anns, k) for image_id, anns in grouped.items()}


def _truth(annotations: list[Mapping[str, Any]], k: int) -> PoseTruth:
    if not annotations:
        return PoseTruth(
            points=np.zeros((0, k, 2)),
            visible=np.zeros((0, k), bool),
            areas=np.zeros(0),
            boxes=np.zeros((0, 4)),
        )
    keypoints = np.array([a["keypoints"] for a in annotations], np.float64).reshape(-1, k, 3)
    boxes_xywh = np.array([a["bbox"] for a in annotations], np.float64)
    boxes = np.concatenate([boxes_xywh[:, :2], boxes_xywh[:, :2] + boxes_xywh[:, 2:]], axis=1)
    areas = np.array(
        [
            float(a.get("area") or w * h)
            for a, (_, _, w, h) in zip(annotations, boxes_xywh, strict=True)
        ]
    )
    visible = keypoints[..., 2] > 0
    keep = visible.any(axis=1)
    return PoseTruth(
        points=keypoints[keep, :, :2],
        visible=visible[keep],
        areas=areas[keep],
        boxes=boxes[keep],
    )


def evaluate_records(
    records: Iterable[ResultRecord],
    truth: Mapping[int, PoseTruth],
    *,
    output: str = "pose",
    skeleton: str = "coco17",
) -> dict[str, Any]:
    """AP / AP50 / AP75 / PCK of the ``output`` keypoints of ``records`` (``obs_id`` = image id).

    Images without a record (dropped or failed) count as having no predictions.

    Raises:
        ConfigError: If a record's output is not keypoints of ``skeleton``.
    """
    sigmas = sigmas_for(skeleton)
    k = len(sigmas)
    predictions: dict[int, KeypointsResult] = {}
    model_ids: set[str] = set()
    for record in records:
        result = record.predictions.get(output)
        model_ids.add(record.model_id)
        if result is None:
            continue
        if not isinstance(result, KeypointsResult) or result.skeleton != skeleton:
            raise ConfigError(f"output {output!r} is not {skeleton} keypoints")
        predictions[record.obs_id] = result
    samples = []
    for image_id, image_truth in truth.items():
        result = predictions.get(image_id)
        if result is None:
            samples.append(PoseSample(np.zeros((0, k, 2)), np.zeros(0), image_truth))
        else:
            samples.append(PoseSample(result.points, result.box_scores, image_truth))
    ap = average_precision(samples, sigmas)
    return {
        "kind": COCO_EVAL_KIND,
        "schema_version": 1,
        "model_ids": sorted(model_ids),
        "images": len(truth),
        "images_with_predictions": sum(1 for i in truth if i in predictions),
        "instances": int(ap["num_truth"]),
        "ap": ap["ap"],
        "ap50": ap["ap50"],
        "ap75": ap["ap75"],
        "pck_0.05": pck(samples, sigmas, alpha=0.05),
        "pck_0.1": pck(samples, sigmas, alpha=0.1),
    }


def render_coco_evaluation(report: Mapping[str, Any], *, annotations: str, config: str) -> str:
    """Markdown summary."""

    def pct(value: float) -> str:
        return "-" if np.isnan(value) else f"{value:.1%}"

    return "\n".join(
        [
            "# Keypoint accuracy",
            "",
            f"- Pipeline: `{config}` ({', '.join(report['model_ids']) or '-'})",
            f"- Ground truth: `{annotations}` — {report['images']} images, "
            f"{report['instances']} instances ({report['images_with_predictions']} images "
            "with predictions)",
            "- Metrics: OKS AP over 0.50:0.95 with COCO annotation areas; PCK relative to box size",
            "",
            "| AP | AP50 | AP75 | PCK@0.05 | PCK@0.1 |",
            "|---:|---:|---:|---:|---:|",
            f"| {pct(report['ap'])} | {pct(report['ap50'])} | {pct(report['ap75'])} | "
            f"{pct(report['pck_0.05'])} | {pct(report['pck_0.1'])} |",
            "",
        ]
    )

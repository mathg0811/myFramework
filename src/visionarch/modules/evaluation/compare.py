"""Agreement of a candidate run with a reference run of the same input.

Typical uses: FP16 vs FP32 (FM-RT-03), CUDA vs CPU, a fine-tuned vs the pretrained model. The
reference plays the role of truth, so the numbers measure *agreement*, not accuracy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from visionarch.modules.evaluation.keypoints import (
    PoseSample,
    PoseTruth,
    average_precision,
    greedy_match,
    oks_matrix,
    pck,
    sigmas_for,
)
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.io import ResultRecord
from visionarch.shared.core.results import DetectionsResult, KeypointsResult, Result
from visionarch.shared.ops.boxes import iou_matrix

COMPARISON_KIND = "visionarch.comparison"
COMPARISON_SCHEMA_VERSION = 1
DETECTION_IOU = 0.5


def compare_runs(
    reference: Iterable[ResultRecord], candidate: Iterable[ResultRecord]
) -> dict[str, Any]:
    """Compare two runs observation by observation (matched by ``obs_id``).

    Raises:
        ConfigError: If the runs share no observation.
    """
    ref = {r.obs_id: r for r in reference}
    cand = {r.obs_id: r for r in candidate}
    common = sorted(ref.keys() & cand.keys())
    if not common:
        raise ConfigError("the runs share no observation (obs_id); compare runs of the same input")
    outputs: dict[str, Any] = {}
    names = sorted({name for i in common for name in ref[i].predictions})
    for name in names:
        pairs = [
            (ref[i].predictions[name], cand[i].predictions.get(name))
            for i in common
            if name in ref[i].predictions
        ]
        outputs[name] = _compare_output(pairs)
    return {
        "kind": COMPARISON_KIND,
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "reference_models": sorted({ref[i].model_id for i in common}),
        "candidate_models": sorted({cand[i].model_id for i in common}),
        "observations": {
            "compared": len(common),
            "only_reference": len(ref.keys() - cand.keys()),
            "only_candidate": len(cand.keys() - ref.keys()),
        },
        "outputs": outputs,
    }


def _compare_output(pairs: Sequence[tuple[Result, Result | None]]) -> dict[str, Any]:
    kind = pairs[0][0].kind
    missing = sum(1 for _, c in pairs if c is None)
    mismatched = sum(1 for _, c in pairs if c is not None and c.kind != kind)
    usable = [(r, c) for r, c in pairs if c is not None and c.kind == kind]
    summary: dict[str, Any] = {
        "kind": kind,
        "observations": len(pairs),
        "missing_in_candidate": missing,
        "kind_mismatch": mismatched,
    }
    if kind == DetectionsResult.kind:
        summary.update(_detections([(r, c) for r, c in usable]))  # type: ignore[misc]
    elif kind == KeypointsResult.kind:
        summary.update(_keypoints([(r, c) for r, c in usable]))  # type: ignore[misc]
    else:
        summary["note"] = f"no comparison defined for {kind!r}"
    return summary


def _detections(pairs: Sequence[tuple[DetectionsResult, DetectionsResult]]) -> dict[str, Any]:
    ref_total = cand_total = matched = 0
    ious: list[float] = []
    score_deltas: list[float] = []
    for ref, cand in pairs:
        ref_total += len(ref)
        cand_total += len(cand)
        similarity = iou_matrix(cand.boxes, ref.boxes)
        same_class = cand.class_ids[:, None] == ref.class_ids[None, :]
        for c, r in greedy_match(cand.scores, np.where(same_class, similarity, 0.0), DETECTION_IOU):
            matched += 1
            ious.append(float(similarity[c, r]))
            score_deltas.append(abs(float(cand.scores[c]) - float(ref.scores[r])))
    return {
        "reference_instances": ref_total,
        "candidate_instances": cand_total,
        "matched": matched,
        "recall": _ratio(matched, ref_total),
        "precision": _ratio(matched, cand_total),
        "mean_iou": _mean(ious),
        "mean_abs_score_delta": _mean(score_deltas),
        "max_abs_score_delta": max(score_deltas, default=float("nan")),
    }


def _keypoints(pairs: Sequence[tuple[KeypointsResult, KeypointsResult]]) -> dict[str, Any]:
    if not pairs:
        return {}
    skeleton = pairs[0][0].skeleton
    if any(r.skeleton != skeleton or c.skeleton != skeleton for r, c in pairs):
        return {"note": "skeletons differ; keypoints not compared"}
    sigmas = sigmas_for(skeleton)
    samples = [
        PoseSample(points=c.points, scores=c.box_scores, truth=PoseTruth.from_keypoints(r))
        for r, c in pairs
    ]
    oks_values: list[float] = []
    displacements: list[float] = []
    for sample in samples:
        similarity = oks_matrix(sample.points, sample.truth, sigmas)
        for p, g in greedy_match(sample.scores, similarity, 0.5):
            oks_values.append(float(similarity[p, g]))
            visible = sample.truth.visible[g]
            delta = (
                np.asarray(sample.points[p], np.float64)[visible] - sample.truth.points[g][visible]
            )
            displacements += np.linalg.norm(delta, axis=-1).tolist()
    ap = average_precision(samples, sigmas)
    return {
        "skeleton": skeleton,
        "reference_instances": int(ap["num_truth"]),
        "candidate_instances": sum(len(c) for _, c in pairs),
        "matched_oks50": len(oks_values),
        "ap": ap["ap"],
        "ap50": ap["ap50"],
        "ap75": ap["ap75"],
        "mean_oks": _mean(oks_values),
        "pck_0.05": pck(samples, sigmas, alpha=0.05),
        "mean_displacement_px": _mean(displacements),
        "p95_displacement_px": (
            float(np.percentile(displacements, 95)) if displacements else float("nan")
        ),
    }


def render_comparison(report: Mapping[str, Any], *, reference: str, candidate: str) -> str:
    """Markdown summary of :func:`compare_runs` output."""
    obs = report["observations"]
    lines = [
        "# Run comparison",
        "",
        f"- Reference: `{reference}` ({', '.join(report['reference_models'])})",
        f"- Candidate: `{candidate}` ({', '.join(report['candidate_models'])})",
        f"- Observations compared: {obs['compared']} (only in reference {obs['only_reference']}, "
        f"only in candidate {obs['only_candidate']})",
        "- The reference plays the role of truth: values measure agreement, not accuracy.",
        "",
    ]
    for name, summary in report["outputs"].items():
        lines += [f"## `{name}` ({summary['kind']})", "", "| metric | value |", "|---|---:|"]
        for key, value in summary.items():
            if key == "kind":
                continue
            lines.append(f"| {key} | {_format(value)} |")
        lines.append("")
    return "\n".join(lines)


def _format(value: Any) -> str:
    if isinstance(value, float):
        return "-" if np.isnan(value) else f"{value:.4f}"
    return str(value)


def _ratio(a: int, b: int) -> float:
    return float("nan") if b == 0 else a / b


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")

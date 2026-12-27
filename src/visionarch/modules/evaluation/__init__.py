"""Evaluation metrics (numpy only): keypoint OKS / AP / PCK and run-to-run agreement.

Shared by benchmarks (FP16 vs FP32, FM-RT-03), the data engine (baseline accuracy, M3), and training
evaluation (M4) — one implementation, so every report computes the same numbers.
"""

from visionarch.modules.evaluation.compare import compare_runs, render_comparison
from visionarch.modules.evaluation.keypoints import (
    OKS_THRESHOLDS,
    PoseSample,
    PoseTruth,
    average_precision,
    greedy_match,
    oks_matrix,
    pck,
    sigmas_for,
)

__all__ = [
    "OKS_THRESHOLDS",
    "PoseSample",
    "PoseTruth",
    "average_precision",
    "compare_runs",
    "greedy_match",
    "oks_matrix",
    "pck",
    "render_comparison",
    "sigmas_for",
]

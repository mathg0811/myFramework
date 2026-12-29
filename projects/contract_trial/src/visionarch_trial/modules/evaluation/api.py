"""Public entry point of the evaluation module."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from visionarch_trial.modules.evaluation._ports import MetricPort
from visionarch_trial.shared.errors import InvalidInputError
from visionarch_trial.shared.types import (
    Case,
    EvaluationReport,
    Head,
    Label,
    Level,
    Prediction,
    RunRecord,
    Verdict,
)


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    """Calls to discard and calls to measure."""

    warmup: int
    repeats: int


@dataclass(frozen=True, slots=True)
class Limit:
    """What a candidate must reach."""

    metric: str
    higher_is_better: bool
    bound: float | None = None
    max_regression: float | None = None


def pair_cases(predictions: tuple[Prediction, ...], labels: tuple[Label, ...]) -> tuple[Case, ...]:
    """One case per labelled step. A prediction's source_id is the label's sample_id."""
    found = {(p.source_id, p.seq): p for p in predictions}
    truth: dict[tuple[str, int], dict[str, Head]] = {}
    for label in labels:
        truth.setdefault((label.sample_id, label.seq), {})[label.head] = label.value
    return tuple(Case(found.get(key), heads) for key, heads in truth.items())


def evaluate(
    subject: str,
    dataset: str,
    cases: tuple[Case, ...],
    metrics: tuple[MetricPort, ...],
    run: RunRecord,
) -> EvaluationReport:
    """Measure accuracy; missed predictions count against the subject."""
    if not cases:
        raise InvalidInputError("no cases")
    values: dict[str, float] = {
        "coverage": sum(case.prediction is not None for case in cases) / len(cases)
    }
    for metric in metrics:
        values.update(metric.compute(cases))
    return EvaluationReport(subject, dataset, values, dict(run.environment), run)


def benchmark(
    subject: str,
    call: Callable[[], object],
    plan: BenchmarkPlan,
    clock_ns: Callable[[], int],
    run: RunRecord,
) -> EvaluationReport:
    """Measure latency of repeated calls, after warm-up."""
    if plan.repeats < 1 or plan.warmup < 0:
        raise InvalidInputError("repeats must be >= 1 and warmup >= 0")
    seconds = []
    for index in range(plan.warmup + plan.repeats):
        began = clock_ns()
        call()
        if index >= plan.warmup:
            seconds.append((clock_ns() - began) / 1e9)
    values = {
        "latency_p50_s": float(np.percentile(seconds, 50)),
        "latency_p99_s": float(np.percentile(seconds, 99)),
    }
    return EvaluationReport(subject, "", values, dict(run.environment), run)


def gate(
    candidate: EvaluationReport, baseline: EvaluationReport | None, limits: tuple[Limit, ...]
) -> tuple[Verdict, ...]:
    """One verdict per limit; a metric that was not measured is rejected."""
    if baseline is not None and baseline.dataset != candidate.dataset:
        raise InvalidInputError("reports measure different datasets")
    base: Mapping[str, float] = baseline.metrics if baseline else {}
    verdicts = []
    for limit in limits:
        value = candidate.metrics.get(limit.metric)
        reason = ""
        sign = 1.0 if limit.higher_is_better else -1.0
        if value is None:
            reason = "not measured"
        elif limit.bound is not None and sign * (value - limit.bound) < 0:
            reason = f"{value:.4g} misses the bound {limit.bound:.4g}"
        elif limit.max_regression is not None:
            if limit.metric not in base:
                reason = "no baseline"
            elif sign * (base[limit.metric] - value) > limit.max_regression:
                reason = f"{value:.4g} regresses from {base[limit.metric]:.4g}"
        level = Level.REJECT if reason else Level.ACCEPT
        verdicts.append(Verdict(level, "gate", limit.metric, reason))
    return tuple(verdicts)

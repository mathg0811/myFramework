import pytest

from tests_helpers import RUN, TWO_BOXES, person
from visionarch_trial.adapters.fakes import CountMetric, camera, one_box
from visionarch_trial.modules.evaluation import (
    BenchmarkPlan,
    Limit,
    benchmark,
    evaluate,
    gate,
    pair_cases,
)
from visionarch_trial.modules.inference import predict
from visionarch_trial.shared.errors import InvalidInputError
from visionarch_trial.shared.types import EvaluationReport, Label, Level


def report(**metrics: float) -> EvaluationReport:
    return EvaluationReport("m", "d@1", metrics, {}, RUN)


@pytest.mark.contract
def test_missed_steps_lower_the_coverage() -> None:
    labels = tuple(Label("a", seq, "person", one_box(), "human:a") for seq in range(4))
    found = predict(person(TWO_BOXES), (camera("a", 0), camera("a", 1), camera("a", 9)))
    result = evaluate("m", "d@1", pair_cases(found, labels), (CountMetric(),), RUN)
    assert result.metrics == {"coverage": 0.5, "boxes_per_case": 2.0}
    with pytest.raises(InvalidInputError):
        evaluate("m", "d@1", (), (), RUN)


@pytest.mark.contract
def test_benchmark_leaves_out_the_warm_up() -> None:
    now = 0
    durations = iter([9_000_000_000, 1_000_000, 1_000_000])

    def call() -> None:
        nonlocal now
        now += next(durations)

    result = benchmark("m", call, BenchmarkPlan(1, 2), lambda: now, RUN)
    assert result.metrics["latency_p99_s"] == pytest.approx(0.001)


@pytest.mark.contract
def test_gate_rejects_regression_and_what_was_not_measured() -> None:
    limits = (
        Limit("ap", higher_is_better=True, max_regression=0.01),
        Limit("latency", higher_is_better=False, bound=0.02),
        Limit("recall", higher_is_better=True, bound=0.5),
    )
    verdicts = gate(report(ap=0.60, latency=0.019), report(ap=0.65), limits)
    assert [v.level for v in verdicts] == [Level.REJECT, Level.ACCEPT, Level.REJECT]

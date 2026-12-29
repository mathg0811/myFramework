import pytest

from tests_helpers import TWO_BOXES, fallback, person, pipeline, plan
from visionarch_trial.adapters.fakes import ListSink, ListSource, camera
from visionarch_trial.modules.execution import RunPlan, advance_step, run, start
from visionarch_trial.modules.inference import Predictor, predict
from visionarch_trial.modules.safety import FallbackPlan
from visionarch_trial.shared.errors import (
    ContractViolationError,
    DependencyTimeoutError,
    DependencyUnavailableError,
    InvalidInputError,
    InvalidOutputError,
)
from visionarch_trial.shared.types import Observation, Prediction, Reaction, StepStatus

LATE = DependencyTimeoutError("late")


def call(model: Predictor) -> object:
    def one(observation: Observation, timeout_s: float | None) -> Prediction:
        return predict(model, (observation,), timeout_s)[0]

    return one


def source(count: int) -> ListSource:
    return ListSource("a", [camera("a", seq) for seq in range(count)])


@pytest.mark.contract
def test_retry_hold_and_expiry() -> None:
    # Step 0: good. Step 1: late once, then good. Later: always late, held for two frames.
    model = person(TWO_BOXES, LATE, TWO_BOXES, LATE)
    sink = ListSink()
    summary = run(source(6), pipeline(call(model)), plan(Reaction.HOLD, hold=0.07), sink)
    status = [record.step.status for record in sink.records]
    assert status == [StepStatus.NEW] * 2 + [StepStatus.HELD] * 2 + [StepStatus.MISSING] * 2
    held = sink.records[3].step
    assert held.prediction is not None
    assert held.prediction.seq == 1
    assert (summary.steps, summary.new, summary.held, summary.missing) == (6, 2, 2, 2)


@pytest.mark.contract
def test_first_step_without_a_good_result_is_missing_not_flagged_as_good() -> None:
    sink = ListSink()
    run(source(1), pipeline(call(person(LATE))), plan(Reaction.HOLD, hold=1.0), sink)
    assert sink.records[0].step.status is StepStatus.MISSING
    assert sink.records[0].step.verdicts[0].rule == "fallback"


@pytest.mark.contract
def test_switch_is_for_one_step_after_a_timeout_and_for_good_when_unavailable() -> None:
    for error, calls in ((LATE, 3), (DependencyUnavailableError("gone"), 1)):
        main, spare = person(error), person(TWO_BOXES)
        reactions = FallbackPlan(1, Reaction.SWITCH, Reaction.MISS, Reaction.SWITCH)
        sink = ListSink()
        parts = pipeline(call(main), spare=call(spare))
        assert run(source(3), parts, RunPlan(reactions, 0), sink).new == 3
        assert main.runtime.calls == calls  # type: ignore[attr-defined]


@pytest.mark.contract
def test_bug_stops_the_run_but_everything_is_closed() -> None:
    items, sink = source(3), ListSink()
    with pytest.raises(ContractViolationError):
        run(items, pipeline(call(person({"x": TWO_BOXES["person"]}))), plan(), sink)
    assert items.closed == 1
    assert sink.closing == ()


@pytest.mark.contract
def test_nan_output_is_not_retried() -> None:
    model = person(InvalidOutputError("nan"))
    run(source(1), pipeline(call(model)), plan(), ListSink())
    assert model.runtime.calls == 1  # type: ignore[attr-defined]


@pytest.mark.contract
def test_wiring_and_order_are_checked() -> None:
    model = pipeline(call(person(TWO_BOXES)))
    with pytest.raises(InvalidInputError):
        start("a", model, RunPlan(fallback(Reaction.SWITCH), 0))
    loop, _ = advance_step(model, plan(), start("a", model, plan()), camera("a", 5))
    with pytest.raises(InvalidInputError):
        advance_step(model, plan(), loop, camera("a", 5))


@pytest.mark.contract
def test_should_stop_ends_a_live_source() -> None:
    sink = ListSink()
    done = run(
        source(9), pipeline(call(person(TWO_BOXES))), plan(), sink, lambda: len(sink.records) >= 2
    )
    assert done.steps == 2

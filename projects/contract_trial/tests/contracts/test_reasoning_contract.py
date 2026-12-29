from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pytest

from tests_helpers import TWO_BOXES, person
from visionarch_trial.adapters.fakes import camera
from visionarch_trial.modules.inference import predict
from visionarch_trial.modules.reasoning import advance, finish, forecast, start
from visionarch_trial.shared.errors import ContractViolationError, InvalidInputError
from visionarch_trial.shared.types import Action, Event, Head, State, Step, StepStatus


class Presence:
    analyzer_id = "presence"
    needs = ("person",)
    gives = ("count",)

    def start(self) -> object:
        return 0

    def update(
        self, step: Step, values: Mapping[str, Head], memory: object
    ) -> tuple[object, Mapping[str, Head], tuple[Event, ...]]:
        assert isinstance(memory, int)
        count = np.array([float(len(values["person"].arrays["score"]))])
        return memory + 1, {"count": Head("vector", {"values": count})}, ()

    def finish(self, memory: object) -> tuple[Event, ...]:
        t = camera("a", 0).t
        assert isinstance(memory, int)
        return (Event("seen", t, t, values={"steps": float(memory)}),)


def step(seq: int, status: StepStatus = StepStatus.NEW) -> Step:
    frame = camera("a", seq)
    found = predict(person(TWO_BOXES), (frame,))[0]
    return Step(frame, status, None if status is StepStatus.MISSING else found)


@pytest.mark.contract
def test_only_new_steps_change_memory() -> None:
    parts = (Presence(),)
    memory = start("a", ("person",), parts)
    statuses = (StepStatus.NEW, StepStatus.HELD, StepStatus.MISSING, StepStatus.NEW)
    for seq, status in enumerate(statuses):
        before = memory
        memory, decision = advance(memory, step(seq, status), parts)
        assert (memory is before) == (status is not StepStatus.NEW)
    assert decision.state is not None
    assert decision.state.values["count"].arrays["values"].tolist() == [2.0]
    assert finish(memory, parts)[0].values == {"steps": 2.0}


@pytest.mark.contract
def test_rejected_head_is_a_gap_not_a_crash() -> None:
    parts = (Presence(),)
    good = step(0)
    assert good.prediction is not None
    empty = replace(good, prediction=replace(good.prediction, heads={}))
    memory, _ = advance(start("a", ("person",), parts), empty, parts)
    assert memory.parts["presence"] == 0


@pytest.mark.contract
def test_wiring_errors_show_up_at_start() -> None:
    with pytest.raises(InvalidInputError):
        start("a", ("ball",), (Presence(),))
    with pytest.raises(InvalidInputError):
        start("a", ("person", "count"), (Presence(),))
    with pytest.raises(InvalidInputError):
        advance(start("b", (), ()), step(0), ())


class World:
    def __init__(self, share: float) -> None:
        self.share = share

    def predict(self, state: State, action: Action | None, horizon_s: float) -> State:
        return replace(state, horizon_s=state.horizon_s + horizon_s * self.share)


@pytest.mark.contract
def test_forecast_is_marked_with_its_horizon() -> None:
    state = State(camera("a", 0).t, {})
    later = forecast(forecast(state, None, 0.5, World(1)), None, 0.5, World(1))
    assert (later.horizon_s, later.t) == (1.0, state.t)
    with pytest.raises(ContractViolationError):
        forecast(state, None, 0.5, World(0.5))
    with pytest.raises(InvalidInputError):
        forecast(state, None, 0.0, World(1))

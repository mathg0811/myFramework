"""The closed loop with a perfect detector in place of the trained model."""

from dataclasses import replace

import numpy as np
import pytest
from shapes_demo.reach import METRES_PER_PX, FollowPolicy, ReachSim
from shapes_demo.rules import UsableImage

from visionarch.adapters.iou_tracker import IouTracker
from visionarch.adapters.metrics import RunMetrics
from visionarch.modules.execution import Pipeline, RunPlan, advance_step, start
from visionarch.modules.safety import FallbackPlan
from visionarch.shared.types import (
    ActionSpace,
    Head,
    Level,
    Observation,
    Prediction,
    Reaction,
    StepRecord,
)


def perfect(observation: Observation, timeout_s: float | None, /) -> Prediction:
    """Always sees the circle, also when the lens is covered: the worst case."""
    x, y = ReachSim.target.centre(observation.seq)
    s = ReachSim.target.size
    arrays = {
        "xyxy_px": np.array([[x - s, y - s, x + s, y + s]]),
        "score": np.ones(1),
        "class_id": np.zeros(1, np.int64),
    }
    heads = {"shape": Head("boxes", arrays)}
    return Prediction("perfect", "reach_sim", observation.seq, observation.t, heads)


def drive(sim: ReachSim) -> list[StepRecord]:
    low, high = np.array([0.05, 0.05]), np.array([0.75, 0.43])
    parts = Pipeline(
        heads=("shape",),
        predict=perfect,
        metrics=RunMetrics(),
        rules=(UsableImage(4.0),),
        analyzers=(IouTracker("shape"),),
        policy=FollowPolicy("circle"),
        space=ActionSpace("table", ("x", "y"), ("m", "m"), low, high, np.array([0.5, 0.5])),
        actuator=sim,
    )
    fallback = FallbackPlan(1, Reaction.MISS, Reaction.MISS, Reaction.STOP)
    plan = RunPlan(fallback, history=1)
    loop, records = start(sim.source_id, parts, plan), []
    while (observation := sim.read()) is not None:
        loop, record = advance_step(parts, plan, loop, observation)
        records.append(record)
    return records


@pytest.mark.sil
def test_the_pointer_reaches_a_moving_target() -> None:
    sim = ReachSim(100)
    drive(sim)
    goal = np.array(ReachSim.target.centre(100)) * METRES_PER_PX
    np.testing.assert_allclose(sim.position(), goal, atol=0.005)


@pytest.mark.sil
def test_a_covered_lens_stops_the_pointer() -> None:
    records = drive(ReachSim(40, dark_frames=(20, 30)))
    stopped = [r.step.observation.seq for r in records if r.action is None]
    assert stopped == list(range(20, 30))
    assert {v.level for v in records[20].step.verdicts} == {Level.REJECT}


@pytest.mark.sil
def test_the_same_seed_gives_the_same_images() -> None:
    one, two = ReachSim(1).read(), ReachSim(1).read()
    assert one is not None and two is not None
    assert np.array_equal(
        np.asarray(one.streams["image"].data), np.asarray(two.streams["image"].data)
    )
    assert replace(one, streams=two.streams).seq == 0

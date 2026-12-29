"""The three design scenarios, end to end, on fakes only."""

import itertools
from collections.abc import Mapping

import numpy as np
import pytest

from tests_helpers import CASCADE, IMAGE, POSE, RUN, TWO_BOXES, person, pipeline, plan, pose
from visionarch_trial.adapters.fakes import (
    CartSim,
    CountMetric,
    LabelTool,
    ListSink,
    ListSource,
    MeanVector,
    Optimizer,
    PersonCodec,
    Reader,
    Runtime,
    Store,
    Tracker,
    camera,
)
from visionarch_trial.modules.data import (
    DatasetPlan,
    IngestItem,
    ReviewPlan,
    build_version,
    collect_labels,
    ingest,
    request_labels,
    select_for_review,
)
from visionarch_trial.modules.evaluation import Limit, evaluate, gate, pair_cases
from visionarch_trial.modules.execution import Pipeline, RunPlan, run
from visionarch_trial.modules.inference import Predictor, cascade, combine, predict
from visionarch_trial.modules.learning import TrainingJob, TrainSpec, export, train
from visionarch_trial.modules.optimization import check_parity, optimize
from visionarch_trial.modules.reasoning import forecast
from visionarch_trial.modules.safety import FallbackPlan
from visionarch_trial.shared.errors import DependencyFailureError
from visionarch_trial.shared.types import (
    Action,
    ActionSpace,
    Event,
    Head,
    HeadSpec,
    Level,
    ModelSpec,
    Observation,
    OptimizePlan,
    Prediction,
    Reaction,
    ReviewItem,
    State,
    Step,
)


class FeetHeight:
    """Project-only analyzer: lives in the project, uses shared types only."""

    analyzer_id = "feet"
    needs = ("pose",)
    gives = ("feet_y",)

    def start(self) -> object:
        return 0

    def update(
        self, step: Step, values: Mapping[str, Head], memory: object
    ) -> tuple[object, Mapping[str, Head], tuple[Event, ...]]:
        assert isinstance(memory, int)
        low = values["pose"].arrays["xy_px"][:, -1, 1]
        event = (Event("on_ground", step.observation.t, step.observation.t),)
        return memory + 1, {"feet_y": Head("vector", {"values": low})}, event

    def finish(self, memory: object) -> tuple[Event, ...]:
        return ()


def test_a_video_analysis_with_a_project_analyzer() -> None:
    first, second = person(TWO_BOXES), pose(POSE)

    def top_down(observation: Observation, timeout_s: float | None) -> Prediction:
        return cascade(first, second, CASCADE, observation, timeout_s)

    parts = Pipeline(
        ("person", "pose"), top_down, pipeline(None).metrics, analyzers=(FeetHeight(),)
    )
    sink = ListSink()
    video = ListSource("match-1", [camera("match-1", seq) for seq in range(10)])
    summary = run(video, parts, plan(), sink)
    assert (summary.new, summary.events) == (10, 10)
    state = sink.records[-1].decision.state
    assert state is not None
    assert state.values["feet_y"].arrays["values"].tolist() == [30.0, 30.0]


def test_a_improvement_cycle_from_hard_cases_to_a_gated_model() -> None:
    store, tool = Store(), LabelTool()
    samples = ingest(tuple(IngestItem(f"s{i}", f"g{i}", (f"{i}.mp4",)) for i in range(8)), store)
    hard = tuple(ReviewItem(s.sample_id, 0, 1.0, ("low score",)) for s in samples)
    ticket = request_labels(select_for_review(hard, ReviewPlan(8, 1, 1)), tool)
    assert collect_labels(ticket, tool) is None
    labels = collect_labels(ticket, tool)
    assert labels is not None
    data = build_version(samples, labels, DatasetPlan("d", "1", {"train": 0.6, "val": 0.4}))
    model = ModelSpec("det", "yolox-s", IMAGE, (HeadSpec("person", "boxes"),))
    job = TrainingJob(model, TrainSpec(data, "train", "val", {"person": 1.0}, 1, 0), "abc", {})
    exported = export(train(job, Reader(), store, Tracker()), "onnx", store)
    small = optimize(exported, OptimizePlan("fp16", "onnx"), Optimizer())
    frames = tuple(camera(sample_id, 0) for sample_id in data.splits["val"])
    full, light = (
        predict(Predictor(a, PersonCodec(), Runtime([TWO_BOXES])), frames)
        for a in (exported, small)
    )
    pairs = tuple(zip(full, light, strict=True))
    assert all(v.level is Level.ACCEPT for v in check_parity(pairs, {"person.xyxy_px": 0.5}))
    val = tuple(label for label in labels if label.sample_id in data.splits["val"])
    report = evaluate("det", "d@1", pair_cases(light, val), (CountMetric(),), RUN)
    limit = Limit("coverage", higher_is_better=True, bound=1.0)
    assert gate(report, None, (limit,))[0].level is Level.ACCEPT


def test_b_real_time_multi_head_plus_ensemble() -> None:
    ball = np.array([[1.0, 1, 3, 3, 0.5]])
    multi = person({**TWO_BOXES, "ball": ball}, heads=("person", "ball"))

    def speed(value: float, frame: Observation) -> Prediction:
        head = Head("vector", {"values": np.array([value])})
        return Prediction(f"speed{value}", frame.source_id, frame.seq, frame.t, {"speed": head})

    def ensemble(frame: Observation, timeout_s: float | None) -> Prediction:
        shared = predict(multi, (frame,), timeout_s)
        votes = tuple(speed(v, frame) for v in (1.0, 3.0))
        return combine((*shared, *votes), {"speed": MeanVector()})

    parts = Pipeline(("person", "ball", "speed"), ensemble, pipeline(None).metrics)
    sink = ListSink()
    live = ListSource("cam", [camera("cam", seq) for seq in range(5)])
    run(live, parts, RunPlan(plan().fallback, 3, timeout_s=0.02, deadline_s=1.0), sink)
    last = sink.records[-1].step.prediction
    assert last is not None
    assert set(last.heads) == {"person", "ball", "speed"}
    assert last.heads["speed"].uncertainty is not None
    assert "deadline_missed" not in parts.metrics.counts  # type: ignore[attr-defined]


class Dynamics:
    """World model: the joint reaches the commanded value."""

    def predict(self, state: State, action: Action | None, horizon_s: float) -> State:
        values = dict(state.values)
        if action is not None:
            values["joint"] = Head("vector", {"values": action.values[-1]})
        return State(state.t, values, state.horizon_s + horizon_s, "dynamics@1")


class Planner:
    """Tries candidates in the world model and proposes the one that ends nearest the goal."""

    def __init__(self, goal: float) -> None:
        self.goal = goal

    def propose(self, state: State, step: Step) -> Action | None:
        here = float(state.values["joint"].arrays["values"][0])
        options = [
            Action("arm", step.observation.t, np.array([[here + d]]), 0.02, 0.1)
            for d in (-0.5, 0.0, 0.01, 0.5)
        ]
        ends = [forecast(state, option, 0.02, Dynamics()) for option in options]
        gaps = [abs(e.values["joint"].arrays["values"][0] - self.goal) for e in ends]
        return options[int(np.argmin(gaps))]


def arm(broken_at: int | None = None) -> tuple[CartSim, ListSink, Pipeline]:
    calls = itertools.count(1)

    def sense(observation: Observation, timeout_s: float | None) -> Prediction:
        value = np.asarray(observation.streams["joints"].data)
        if next(calls) == broken_at:
            raise RuntimeError("bug in project code")
        head = Head("vector", {"values": value})
        return Prediction("sense", "sim", observation.seq, observation.t, {"joint": head})

    limits = (np.array([-1.0]), np.array([0.8]), np.array([2.0]))
    space = ActionSpace("arm", ("joint",), ("rad",), *limits)
    sim = CartSim()
    parts = Pipeline(
        ("joint",),
        sense,
        pipeline(None).metrics,
        policy=Planner(1.0),
        space=space,
        actuator=sim,
    )
    return sim, ListSink(), parts


def test_c_closed_loop_with_world_model_and_shield() -> None:
    sim, sink, parts = arm()
    run(sim, parts, plan(), sink)
    steps = np.diff([0.0, *sim.commands])
    assert max(sim.commands) <= 0.8
    assert np.max(np.abs(steps)) <= 2.0 * 0.02 + 1e-9
    assert sim.commands[-1] > 0.75
    assert sim.halted == 1
    first = sink.records[0].action
    assert first is not None
    assert first.verdicts[0].level is Level.FLAG


def test_c_actuator_halts_after_a_crash() -> None:
    sim, sink, parts = arm(broken_at=3)
    with pytest.raises(RuntimeError, match="bug in project code"):
        run(sim, parts, plan(), sink)
    assert (sim.halted, sim.closed) == (1, 1)


def test_c_missing_perception_halts_and_moves_nothing() -> None:
    def dead(observation: Observation, timeout_s: float | None) -> Prediction:
        raise DependencyFailureError("camera cable")

    sim, sink, parts = arm()
    blind = Pipeline(
        parts.heads, dead, parts.metrics, policy=parts.policy, space=parts.space, actuator=sim
    )
    miss = FallbackPlan(1, Reaction.MISS, Reaction.MISS, Reaction.STOP)
    assert run(sim, blind, RunPlan(miss, 0), sink).missing == 50
    assert not sim.commands
    assert sim.halted == 51

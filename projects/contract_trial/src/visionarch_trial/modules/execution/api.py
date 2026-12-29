"""Public entry point of the execution module."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from visionarch_trial.modules.execution._ports import (
    ActuatorPort,
    MetricsPort,
    PredictPort,
    SinkPort,
    SourcePort,
)
from visionarch_trial.modules.reasoning import AnalyzerPort, Memory, PolicyPort, advance, finish
from visionarch_trial.modules.reasoning import start as start_reasoning
from visionarch_trial.modules.safety import (
    FallbackPlan,
    RulePort,
    check,
    check_plan,
    react,
    shield,
)
from visionarch_trial.shared.errors import (
    DependencyUnavailableError,
    InvalidInputError,
    VisionArchError,
)
from visionarch_trial.shared.types import (
    ActionSpace,
    Decision,
    Event,
    Level,
    Observation,
    Prediction,
    Reaction,
    ShieldedAction,
    Step,
    StepRecord,
    StepStatus,
    Verdict,
)


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Numbers of a run."""

    fallback: FallbackPlan
    history: int
    timeout_s: float | None = None
    deadline_s: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Pipeline:
    """The parts that handle one step. An actuator needs a policy and an action space."""

    heads: tuple[str, ...]
    predict: PredictPort
    metrics: MetricsPort
    spare: PredictPort | None = None
    rules: tuple[RulePort, ...] = ()
    analyzers: tuple[AnalyzerPort, ...] = ()
    policy: PolicyPort | None = None
    space: ActionSpace | None = None
    actuator: ActuatorPort | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Loop:
    """Everything carried from one step to the next, for one source."""

    memory: Memory
    history: tuple[Step, ...] = ()
    good: Prediction | None = None
    on_spare: bool = False
    last_seq: int = -1


@dataclass(frozen=True, slots=True)
class RunSummary:
    """What happened in a run."""

    steps: int
    new: int
    held: int
    missing: int
    events: int


def start(source_id: str, pipeline: Pipeline, plan: RunPlan) -> Loop:
    """Check that the parts fit together, before any data flows."""
    check_plan(plan.fallback, has_spare=pipeline.spare is not None)
    acting = (pipeline.policy, pipeline.space, pipeline.actuator)
    if any(part is not None for part in acting) and any(part is None for part in acting):
        raise InvalidInputError("policy, space, and actuator are given together or not at all")
    if plan.history < 0:
        raise InvalidInputError("history must be >= 0")
    return Loop(start_reasoning(source_id, pipeline.heads, pipeline.analyzers))


def _predict(
    pipeline: Pipeline, plan: RunPlan, loop: Loop, observation: Observation
) -> tuple[Loop, StepStatus, Prediction | None, tuple[Verdict, ...]]:
    """Get a prediction, or carry out the reaction that safety chooses."""
    age = observation.t.seconds_since(loop.good.t) if loop.good else None
    verdicts: list[Verdict] = []
    use_spare, attempt = loop.on_spare, 1
    while True:
        call = pipeline.spare if use_spare and pipeline.spare else pipeline.predict
        try:
            found = call(observation, plan.timeout_s)
            return loop, StepStatus.NEW, found, tuple(verdicts)
        except VisionArchError as error:
            reaction = react(error, attempt, age, plan.fallback)
            if reaction is Reaction.STOP:
                raise
            if reaction is Reaction.SWITCH and use_spare:
                reaction = Reaction.MISS
            why = f"{type(error).__name__}: {error}"
            verdicts.append(Verdict(Level.FLAG, "fallback", str(reaction), why))
            pipeline.metrics.count("fallback", {"reaction": str(reaction)})
            if reaction is Reaction.SWITCH and isinstance(error, DependencyUnavailableError):
                loop = replace(loop, on_spare=True)
        if reaction is Reaction.RETRY:
            attempt += 1
        elif reaction is Reaction.SWITCH:
            use_spare, attempt = True, 1
        elif reaction is Reaction.HOLD:
            return loop, StepStatus.HELD, loop.good, tuple(verdicts)
        else:
            return loop, StepStatus.MISSING, None, tuple(verdicts)


def _act(pipeline: Pipeline, decision: Decision) -> ShieldedAction | None:
    """Pass a proposal through the shield; without a safe command, halt."""
    if pipeline.actuator is None or pipeline.space is None:
        return None
    if decision.proposal is None:
        pipeline.actuator.halt()
        return None
    action = shield(
        decision.proposal, pipeline.space, pipeline.actuator.position(), pipeline.actuator.now()
    )
    if action.command is None:
        pipeline.actuator.halt()
    else:
        pipeline.actuator.apply(action)
    return action


def advance_step(
    pipeline: Pipeline, plan: RunPlan, loop: Loop, observation: Observation
) -> tuple[Loop, StepRecord]:
    """Handle one observation: predict, check, reason, act. For callers that own the loop."""
    if observation.seq <= loop.last_seq:
        raise InvalidInputError(f"seq {observation.seq} does not follow {loop.last_seq}")
    began = time.monotonic()
    loop, status, prediction, verdicts = _predict(pipeline, plan, loop, observation)
    predicted = time.monotonic()
    good = loop.good
    if status is StepStatus.NEW and prediction is not None:
        checked = check(prediction, observation, loop.history, pipeline.rules)
        prediction, verdicts = checked.prediction, verdicts + checked.verdicts
        if all(v.level is not Level.REJECT for v in checked.verdicts):
            good = prediction
    step = Step(observation, status, prediction, verdicts)
    memory, decision = advance(loop.memory, step, pipeline.analyzers, pipeline.policy)
    action = _act(pipeline, decision)
    total = time.monotonic() - began
    seconds = {"predict": predicted - began, "total": total}
    for verdict in step.verdicts + (action.verdicts if action else ()):
        pipeline.metrics.count("verdict", {"rule": verdict.rule, "level": str(verdict.level)})
    for name, value in seconds.items():
        pipeline.metrics.time(name, value)
    if plan.deadline_s is not None and total > plan.deadline_s:
        pipeline.metrics.count("deadline_missed", {})
    history = (*loop.history, step)[-plan.history :] if plan.history else ()
    loop = replace(loop, memory=memory, history=history, good=good, last_seq=observation.seq)
    return loop, StepRecord(step, decision, action, seconds)


def run(
    source: SourcePort,
    pipeline: Pipeline,
    plan: RunPlan,
    sink: SinkPort,
    should_stop: Callable[[], bool] = lambda: False,
) -> RunSummary:
    """Run until the source ends or should_stop. Always halts the actuator and closes both ends."""
    counts = dict.fromkeys(StepStatus, 0)
    events = 0
    closing: tuple[Event, ...] = ()
    try:
        loop = start(source.source_id, pipeline, plan)
        while not should_stop() and (observation := source.read()) is not None:
            loop, record = advance_step(pipeline, plan, loop, observation)
            sink.write(record)
            counts[record.step.status] += 1
            events += len(record.decision.events)
        closing = finish(loop.memory, pipeline.analyzers)
    finally:
        _release(pipeline.actuator, source, sink, closing)
    return RunSummary(
        steps=sum(counts.values()),
        new=counts[StepStatus.NEW],
        held=counts[StepStatus.HELD],
        missing=counts[StepStatus.MISSING],
        events=events + len(closing),
    )


def _release(
    actuator: ActuatorPort | None, source: SourcePort, sink: SinkPort, closing: tuple[Event, ...]
) -> None:
    """Halt first; every part is released even if another one fails."""
    try:
        if actuator is not None:
            actuator.halt()
    finally:
        try:
            source.close()
        finally:
            sink.close(closing)

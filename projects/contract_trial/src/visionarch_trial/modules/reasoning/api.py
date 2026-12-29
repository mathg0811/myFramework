"""Public entry point of the reasoning module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from visionarch_trial.modules.reasoning._ports import AnalyzerPort, PolicyPort, WorldModelPort
from visionarch_trial.shared.errors import ContractViolationError, InvalidInputError
from visionarch_trial.shared.types import (
    Action,
    Decision,
    Event,
    Head,
    State,
    Step,
    StepStatus,
)


@dataclass(frozen=True, slots=True, eq=False)
class Memory:
    """Everything reasoning remembers about one source."""

    source_id: str
    state: State | None
    parts: Mapping[str, object]


def start(source_id: str, heads: tuple[str, ...], analyzers: tuple[AnalyzerPort, ...]) -> Memory:
    """Check that every analyzer gets what it needs, and return empty memory."""
    known = set(heads)
    for analyzer in analyzers:
        if missing := set(analyzer.needs) - known:
            raise InvalidInputError(f"{analyzer.analyzer_id} needs {sorted(missing)}")
        if clash := set(analyzer.gives) & known:
            raise InvalidInputError(f"{analyzer.analyzer_id} redefines {sorted(clash)}")
        known |= set(analyzer.gives)
    return Memory(source_id, None, {a.analyzer_id: a.start() for a in analyzers})


def advance(
    memory: Memory,
    step: Step,
    analyzers: tuple[AnalyzerPort, ...],
    policy: PolicyPort | None = None,
) -> tuple[Memory, Decision]:
    """Digest one step. Only a NEW step changes memory; a MISSING step gives no proposal."""
    if step.observation.source_id != memory.source_id:
        raise InvalidInputError("memory belongs to another source")
    events: list[Event] = []
    if step.status is StepStatus.NEW and step.prediction is not None:
        values: dict[str, Head] = dict(step.prediction.heads)
        parts = dict(memory.parts)
        for analyzer in analyzers:
            if not set(analyzer.needs) <= set(values):
                continue  # a rejected head: the analyzer sees a gap in time
            part, given, found = analyzer.update(step, values, parts[analyzer.analyzer_id])
            if set(given) != set(analyzer.gives):
                raise ContractViolationError(f"{analyzer.analyzer_id} gave {sorted(given)}")
            parts[analyzer.analyzer_id] = part
            values.update(given)
            events.extend(found)
        state = State(t=step.prediction.t, values=values)
        memory = replace(memory, state=state, parts=parts)
    proposal = None
    if policy is not None and memory.state is not None and step.status is not StepStatus.MISSING:
        proposal = policy.propose(memory.state, step)
    return memory, Decision(memory.state, tuple(events), proposal)


def finish(memory: Memory, analyzers: tuple[AnalyzerPort, ...]) -> tuple[Event, ...]:
    """Close what is still open at the end of a stream."""
    return tuple(e for a in analyzers for e in a.finish(memory.parts[a.analyzer_id]))


def forecast(state: State, action: Action | None, horizon_s: float, world: WorldModelPort) -> State:
    """Ask a world model what happens next."""
    if not horizon_s > 0:
        raise InvalidInputError("horizon_s must be > 0")
    result = world.predict(state, action, horizon_s)
    if abs(result.horizon_s - state.horizon_s - horizon_s) > 1e-9 or result.t != state.t:
        raise ContractViolationError("a forecast keeps t and adds its horizon")
    return result

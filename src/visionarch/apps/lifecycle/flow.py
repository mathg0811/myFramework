"""Order of the model-building stages. Ordinary code: it computes nothing itself and asks no agent.

A command calls ``run_until_blocked``. It stops where a person or a remote machine is needed; the
saved state lets the next call continue from there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TypeVar

from visionarch.modules.data import (
    DatasetPlan,
    LabelToolPort,
    Purpose,
    ReviewPlan,
    build_version,
    check_use,
    collect_labels,
    request_labels,
    select_for_review,
)
from visionarch.modules.evaluation import Limit, MetricPort, evaluate, gate, pair_cases
from visionarch.modules.inference import Predictor, predict
from visionarch.modules.learning import (
    ArtifactStorePort,
    RemoteTrainerPort,
    SampleReaderPort,
    TrackerPort,
    TrainingJob,
    check_job,
    collect,
    export,
    submit,
    train,
)
from visionarch.modules.optimization import OptimizerPort, check_parity, optimize
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.types import (
    DatasetVersion,
    EvaluationReport,
    Label,
    Level,
    ModelArtifact,
    Observation,
    OptimizePlan,
    Prediction,
    ReviewItem,
    Sample,
    Verdict,
)

T = TypeVar("T")
CALIBRATION_SAMPLES = 64


class Stage(StrEnum):
    """The next thing to do."""

    LABEL = "label"
    WAIT_LABELS = "wait_labels"
    TRAIN = "train"
    WAIT_TRAINING = "wait_training"
    OPTIMIZE = "optimize"
    EVALUATE = "evaluate"
    WAIT_APPROVAL = "wait_approval"
    RELEASED = "released"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class LifecycleState:
    """Everything known so far; saved after every stage."""

    stage: Stage = Stage.LABEL
    ticket: str = ""
    dataset: DatasetVersion | None = None
    exported: ModelArtifact | None = None
    candidate: ModelArtifact | None = None
    report: EvaluationReport | None = None
    verdicts: tuple[Verdict, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class LifecyclePlan:
    """What one configuration file says about building a model."""

    samples: tuple[Sample, ...]
    candidates: tuple[ReviewItem, ...]
    earlier_labels: tuple[Label, ...]
    review: ReviewPlan
    dataset: DatasetPlan
    test_split: str
    job: Callable[[DatasetVersion], TrainingJob]
    optimize: OptimizePlan
    tolerances: Mapping[str, float]
    limits: tuple[Limit, ...]
    baseline: EvaluationReport | None = None


@dataclass(frozen=True, slots=True, eq=False)
class LifecycleParts:
    """Adapters, chosen by the configuration. Without remote, training runs on this machine."""

    label_tool: LabelToolPort
    reader: SampleReaderPort
    store: ArtifactStorePort
    tracker: TrackerPort
    optimizer: OptimizerPort
    load: Callable[[ModelArtifact], Predictor]
    metrics: tuple[MetricPort, ...]
    release: Callable[[ModelArtifact, EvaluationReport], None]
    remote: RemoteTrainerPort | None = None


def _known(value: T | None, name: str) -> T:
    if value is None:
        raise InvalidInputError(f"the saved state has no {name}")
    return value


def _label(state: LifecycleState, plan: LifecyclePlan, parts: LifecycleParts) -> LifecycleState:
    chosen = select_for_review(plan.candidates, plan.review)
    if not chosen:
        return _build(state, plan, ())
    ticket = request_labels(chosen, parts.label_tool)
    return replace(state, stage=Stage.WAIT_LABELS, ticket=ticket)


def _wait_labels(
    state: LifecycleState, plan: LifecyclePlan, parts: LifecycleParts
) -> LifecycleState:
    labels = collect_labels(state.ticket, parts.label_tool)
    return state if labels is None else _build(state, plan, labels)


def _build(state: LifecycleState, plan: LifecyclePlan, labels: tuple[Label, ...]) -> LifecycleState:
    dataset = build_version(plan.samples, plan.earlier_labels + labels, plan.dataset)
    return replace(state, stage=Stage.TRAIN, ticket="", dataset=dataset)


def _train(state: LifecycleState, plan: LifecyclePlan, parts: LifecycleParts) -> LifecycleState:
    dataset = _known(state.dataset, "dataset")
    purpose = Purpose.TRAIN if parts.remote is None else Purpose.TRAIN_REMOTE
    if forbidden := check_use(dataset, purpose):
        return replace(state, stage=Stage.REJECTED, verdicts=forbidden)
    job = plan.job(dataset)
    if problems := check_job(job):
        return replace(state, stage=Stage.REJECTED, verdicts=problems)
    if parts.remote is not None:
        return replace(state, stage=Stage.WAIT_TRAINING, ticket=submit(job, parts.remote))
    return _export(state, plan, parts, train(job, parts.reader, parts.store, parts.tracker))


def _wait_training(
    state: LifecycleState, plan: LifecyclePlan, parts: LifecycleParts
) -> LifecycleState:
    if parts.remote is None:
        raise InvalidInputError("the state waits for a remote job, but no remote is configured")
    trained = collect(state.ticket, parts.remote)
    return state if trained is None else _export(state, plan, parts, trained)


def _export(
    state: LifecycleState, plan: LifecyclePlan, parts: LifecycleParts, trained: ModelArtifact
) -> LifecycleState:
    exported = export(trained, plan.optimize.format, parts.store)
    return replace(state, stage=Stage.OPTIMIZE, ticket="", exported=exported)


def _typical_inputs(
    dataset: DatasetVersion, plan: LifecyclePlan, parts: LifecycleParts
) -> tuple[Observation, ...]:
    """First step of every sample outside the test split, up to a limit."""
    held_out = set(dataset.splits[plan.test_split])
    chosen = [sample for sample in dataset.samples if sample.sample_id not in held_out]
    return tuple(next(iter(parts.reader.read(s))) for s in chosen[:CALIBRATION_SAMPLES])


def _optimize(state: LifecycleState, plan: LifecyclePlan, parts: LifecycleParts) -> LifecycleState:
    exported = _known(state.exported, "exported model")
    calibration: tuple[Observation, ...] = ()
    if plan.optimize.precision == "int8":  # only this one needs to see typical inputs
        calibration = _typical_inputs(_known(state.dataset, "dataset"), plan, parts)
    candidate = optimize(exported, plan.optimize, parts.optimizer, calibration)
    return replace(state, stage=Stage.EVALUATE, candidate=candidate)


def _predictions(
    artifact: ModelArtifact, samples: tuple[Sample, ...], parts: LifecycleParts
) -> tuple[Prediction, ...]:
    predictor = parts.load(artifact)
    return tuple(
        predict(predictor, (observation,))[0]
        for sample in samples
        for observation in parts.reader.read(sample)
    )


def _evaluate(state: LifecycleState, plan: LifecyclePlan, parts: LifecycleParts) -> LifecycleState:
    dataset = _known(state.dataset, "dataset")
    candidate = _known(state.candidate, "candidate")
    ids = set(dataset.splits[plan.test_split])
    samples = tuple(sample for sample in dataset.samples if sample.sample_id in ids)
    labels = tuple(label for label in dataset.labels if label.sample_id in ids)
    reference = _predictions(_known(state.exported, "exported model"), samples, parts)
    found = _predictions(candidate, samples, parts)
    report = evaluate(
        f"{candidate.name}@{candidate.version}",
        f"{dataset.name}@{dataset.version}",
        pair_cases(found, labels),
        parts.metrics,
        candidate.run,
    )
    verdicts = check_parity(tuple(zip(reference, found, strict=True)), plan.tolerances)
    verdicts += gate(report, plan.baseline, plan.limits)
    failed = any(verdict.level is Level.REJECT for verdict in verdicts)
    stage = Stage.REJECTED if failed else Stage.WAIT_APPROVAL
    return replace(state, stage=stage, report=report, verdicts=verdicts)


STAGES: Mapping[
    Stage, Callable[[LifecycleState, LifecyclePlan, LifecycleParts], LifecycleState]
] = {
    Stage.LABEL: _label,
    Stage.WAIT_LABELS: _wait_labels,
    Stage.TRAIN: _train,
    Stage.WAIT_TRAINING: _wait_training,
    Stage.OPTIMIZE: _optimize,
    Stage.EVALUATE: _evaluate,
}


def run_until_blocked(
    state: LifecycleState,
    plan: LifecyclePlan,
    parts: LifecycleParts,
    save: Callable[[LifecycleState], None],
) -> LifecycleState:
    """Run stage after stage until one has to wait or the model is ready for a decision."""
    while state.stage in STAGES:
        following = STAGES[state.stage](state, plan, parts)
        if following.stage is state.stage:
            return state
        state = following
        save(state)
    return state


def approve(
    state: LifecycleState, parts: LifecycleParts, save: Callable[[LifecycleState], None]
) -> LifecycleState:
    """Release a model. Called only by the command that a person runs."""
    if state.stage is not Stage.WAIT_APPROVAL:
        raise InvalidInputError(f"nothing to approve in stage {state.stage}")
    parts.release(_known(state.candidate, "candidate"), _known(state.report, "report"))
    state = replace(state, stage=Stage.RELEASED)
    save(state)
    return state

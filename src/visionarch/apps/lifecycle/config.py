"""Build configuration: data, model, training, optimization, and limits in one file."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import Field

from visionarch.adapters.files import (
    JsonlTracker,
    LabelFolder,
    read_document,
    steps_to_review,
)
from visionarch.adapters.machine import code_version, describe_machine
from visionarch.adapters.media import SampleReader
from visionarch.adapters.onnx_optimizer import OnnxOptimizer
from visionarch.apps.lifecycle.flow import LifecycleParts, LifecyclePlan
from visionarch.apps.measure.main import METRICS
from visionarch.apps.parts import Workshop
from visionarch.apps.settings import Entry, File, Section
from visionarch.modules.data import DatasetPlan, ReviewPlan
from visionarch.modules.evaluation import Limit
from visionarch.modules.learning import TrainingJob, TrainSpec
from visionarch.shared.types import (
    DatasetVersion,
    EvaluationReport,
    Label,
    ModelSpec,
    OptimizePlan,
    Params,
    ReviewItem,
    Sample,
)


class Data(Section):
    """Documents written by ``ingest``, by runs, and by earlier builds."""

    name: str
    version: str
    samples: str
    shares: dict[str, float]
    labels: tuple[str, ...] = ()
    candidates: tuple[ReviewItem, ...] = ()
    runs: tuple[str, ...] = ()  # results of runs; doubtful steps become candidates
    previous: str = ""  # dataset whose splits are kept
    review: ReviewPlan = ReviewPlan(budget=0, per_sample=1, min_gap=1)


class Train(Section):
    """``TrainSpec`` without the dataset, which the flow adds."""

    train_split: str = "train"
    val_split: str = "val"
    loss_weights: dict[str, float]
    epochs: int
    seed: int = 0
    freeze: tuple[str, ...] = ()
    params: Params = Field(default_factory=dict)


class Check(Section):
    """How the finished model is measured before a person decides."""

    test_split: str = "test"
    metrics: tuple[Entry, ...]
    limits: tuple[Limit, ...]
    tolerances: dict[str, float] = Field(default_factory=dict)
    baseline: str = ""


class BuildConfig(File):
    """One experiment."""

    data: Data
    model: ModelSpec
    train: Train
    optimize: OptimizePlan
    check: Check
    remote: Entry | None = None


def make_plan(config: BuildConfig) -> LifecyclePlan:
    """What to do."""
    environment = describe_machine()
    code, data = code_version(), config.data
    previous = read_document(DatasetVersion, Path(data.previous)) if data.previous else None
    baseline = config.check.baseline
    labels: tuple[Label, ...] = ()
    for path in data.labels:
        labels += read_document(tuple[Label, ...], Path(path))
    candidates = data.candidates
    for path in data.runs:
        candidates += steps_to_review(Path(path))

    def job(dataset: DatasetVersion) -> TrainingJob:
        values = {name: getattr(config.train, name) for name in Train.model_fields}
        return TrainingJob(config.model, TrainSpec(dataset=dataset, **values), code, environment)

    return LifecyclePlan(
        samples=read_document(tuple[Sample, ...], Path(data.samples)),
        candidates=candidates,
        earlier_labels=labels,
        review=data.review,
        dataset=DatasetPlan(data.name, data.version, data.shares, previous),
        test_split=config.check.test_split,
        job=job,
        optimize=config.optimize,
        tolerances=config.check.tolerances,
        limits=config.check.limits,
        baseline=read_document(EvaluationReport, Path(baseline)) if baseline else None,
    )


def make_parts(config: BuildConfig, workshop: Workshop) -> LifecycleParts:
    """What to do it with."""
    root: Path = workshop.root
    known: Mapping[str, type] = METRICS
    return LifecycleParts(
        label_tool=LabelFolder(root / "labelling"),
        reader=SampleReader(workshop.store, config.model.inputs[0].name),
        store=workshop.store,
        tracker=JsonlTracker(root / f"{config.model.name}-{config.data.version}-training.jsonl"),
        optimizer=OnnxOptimizer(workshop.store, workshop.codec),
        load=workshop.predictor,
        metrics=tuple(workshop.part(entry, dict(known)) for entry in config.check.metrics),
        release=workshop.registry.release,
        remote=workshop.part(config.remote, {}) if config.remote else None,
    )

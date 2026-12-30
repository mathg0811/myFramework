"""``visionarch evaluate`` and ``visionarch bench``: accuracy and latency of existing models."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

from visionarch.adapters.files import read_document, write_document
from visionarch.adapters.media import SampleReader
from visionarch.adapters.metrics import ClassAccuracy, CocoBoxes
from visionarch.apps.parts import Workshop, make_record
from visionarch.apps.run.config import RunConfig, assemble
from visionarch.apps.run.main import SOURCES
from visionarch.apps.settings import Entry, File, load
from visionarch.modules.evaluation import BenchmarkPlan, benchmark, evaluate, pair_cases
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.funcs.serialize import to_plain
from visionarch.shared.types import EvaluationReport, Label, Sample

METRICS = {"coco_boxes": CocoBoxes, "class_accuracy": ClassAccuracy}


class EvaluateConfig(File):
    """A model, labelled samples, and what to measure."""

    predict: Entry
    dataset: str
    samples: str
    labels: str
    metrics: tuple[Entry, ...]
    report: str


def _finish(report: EvaluationReport, path: str) -> dict[str, object]:
    write_document(Path(path), report)
    return {"metrics": to_plain(report.metrics), "report": path}


def accuracy(path: str) -> dict[str, object]:
    """Predict every labelled sample and measure."""
    config = load(EvaluateConfig, path)
    workshop = Workshop(config.project, config.machine)
    predict = workshop.predict_port(config.predict)
    reader = SampleReader(workshop.store)
    samples = read_document(tuple[Sample, ...], Path(config.samples))
    labels = read_document(tuple[Label, ...], Path(config.labels))
    found = tuple(
        predict(observation, None) for sample in samples for observation in reader.read(sample)
    )
    if not found:
        raise InvalidInputError(f"{config.samples} holds no samples")
    metrics = tuple(workshop.part(entry, dict(METRICS)) for entry in config.metrics)
    record = make_record("evaluate", config.model_dump(mode="json"), (config.dataset,))
    cases = pair_cases(found, labels)
    return _finish(
        evaluate(found[0].model_id, config.dataset, cases, metrics, record), config.report
    )


def latency(path: str, warmup: int, repeats: int, out: str) -> dict[str, object]:
    """Time the prediction of a run configuration on the first frames of its source."""
    config = load(RunConfig, path)
    if config.source is None:
        raise InvalidInputError(f"{path}: source is required")
    workshop = Workshop(config.project, config.machine)
    source = workshop.part(config.source, dict(SOURCES))
    try:
        frames = list(itertools.islice(iter(source.read, None), 32))
    finally:
        source.close()
    if not frames:
        raise InvalidInputError(f"{path}: the source is empty")
    predict, turn = assemble(config, workshop, source).pipeline.predict, itertools.cycle(frames)
    subject = predict(frames[0], None).model_id
    record = make_record("bench", config.model_dump(mode="json"))
    plan = BenchmarkPlan(warmup, repeats)
    report = benchmark(
        subject, lambda: predict(next(turn), None), plan, time.perf_counter_ns, record
    )
    return _finish(report, out)

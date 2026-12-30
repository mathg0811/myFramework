"""Public entry point of the learning module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import Any

from visionarch.modules.learning._ports import (
    ArtifactStorePort,
    RemoteTrainerPort,
    SampleReaderPort,
    TrackerPort,
)
from visionarch.shared.errors import DependencyUnavailableError, InvalidInputError
from visionarch.shared.funcs.rights import bound_to_this_machine, strictest
from visionarch.shared.funcs.serialize import content_sha256, to_document
from visionarch.shared.types import (
    DatasetVersion,
    FileRef,
    Head,
    Level,
    ModelArtifact,
    ModelSpec,
    Params,
    RunRecord,
    Verdict,
)


@dataclass(frozen=True, slots=True)
class TrainSpec:
    """Training settings; separate from the model definition."""

    dataset: DatasetVersion
    train_split: str
    val_split: str
    loss_weights: Mapping[str, float]  # one entry per trained head
    epochs: int
    seed: int
    freeze: tuple[str, ...] = ()
    params: Params = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrainingJob:
    """Everything needed to train, here or on a remote machine."""

    model: ModelSpec
    train: TrainSpec
    code_version: str
    environment: Mapping[str, str]


def check_job(job: TrainingJob) -> tuple[Verdict, ...]:
    """Problems that would make the job fail or mean something else than intended."""
    names = {head.name for head in job.model.heads}
    problems = []
    if not set(job.train.loss_weights) <= names:
        problems.append(("loss_weights", "a loss names no head of the model"))
    if not names - set(job.train.freeze) <= set(job.train.loss_weights):
        problems.append(("heads", "a head has neither a loss nor a freeze entry"))
    parts = names | {"backbone"}
    if not set(job.train.freeze) <= parts:
        problems.append(("freeze", "an entry names no part of the model"))
    if not job.train.loss_weights or parts <= set(job.train.freeze):
        problems.append(("freeze", "nothing is left to train"))
    if not job.train.dataset.splits.get(job.train.train_split):
        problems.append(("train_split", "the split is empty"))
    if job.train.train_split == job.train.val_split:
        problems.append(("val_split", "training and validation use the same split"))
    return tuple(Verdict(Level.REJECT, "job", target, why) for target, why in problems)


def _require_valid(job: TrainingJob) -> None:
    if problems := check_job(job):
        raise InvalidInputError("; ".join(f"{p.target}: {p.reason}" for p in problems))


def _training_code() -> ModuleType:
    """Import PyTorch only when it is needed; the other functions work without it."""
    try:
        from visionarch.modules.learning._funcs import loop
    except ModuleNotFoundError as error:
        raise DependencyUnavailableError(f"training needs {error.name}") from error
    return loop


def _examples(job: TrainingJob, split: str, reader: SampleReaderPort) -> list[Any]:
    """Labelled steps of one split, at the input size of the model."""
    loop = _training_code()
    names = {head.name for head in job.model.heads}
    stream = job.model.inputs[0].name
    truth: dict[str, dict[int, dict[str, Head]]] = {}
    for label in job.train.dataset.labels:
        if label.head in names:
            truth.setdefault(label.sample_id, {}).setdefault(label.seq, {})[label.head] = (
                label.value
            )
    wanted = set(job.train.dataset.splits.get(split, ()))
    examples = [
        loop.make_example(job.model, observation.streams[stream].data, steps[observation.seq])
        for sample in job.train.dataset.samples
        if sample.sample_id in wanted and (steps := truth.get(sample.sample_id))
        for observation in reader.read(sample)
        if observation.seq in steps
    ]
    if not examples and split == job.train.train_split:
        raise InvalidInputError(f"split {split!r} has no labelled steps")
    return examples


def train(
    job: TrainingJob,
    reader: SampleReaderPort,
    store: ArtifactStorePort,
    tracker: TrackerPort,
    resume_from: FileRef | None = None,
) -> ModelArtifact:
    """Train on this machine and return a finished model."""
    _require_valid(job)
    loop = _training_code()
    trainer = loop.Trainer(job.model, job.train.params, job.train.seed, job.train.epochs)
    if resume_from is not None:
        trainer.load(store.load(resume_from), weights_only=False)
    elif job.model.weights is not None:
        trainer.load(store.load(job.model.weights), weights_only=True)
    trainer.fit(
        _examples(job, job.train.train_split, reader),
        _examples(job, job.train.val_split, reader),
        job.train.loss_weights,
        job.train.freeze,
        tracker.log,
    )
    digest = content_sha256(job)
    file = store.save(f"{job.model.name}-{digest[:12]}.pt", trainer.dump())
    run = RunRecord(
        run_id=f"train-{digest[:12]}",
        kind="train",
        config_sha256=digest,
        code_version=job.code_version,
        environment=job.environment,
        inputs=(f"{job.train.dataset.name}@{job.train.dataset.version}",),
    )
    samples = job.train.dataset.samples
    licenses = [sample.license for sample in samples]
    if job.model.weights is not None:
        licenses.append(job.model.weights_license)
    return ModelArtifact(
        name=job.model.name,
        version=digest[:12],
        spec=job.model,
        format="torch",
        precision="fp32",
        files=(file,),
        run=run,
        license=strictest(licenses),
        license_notes=tuple(sorted({s.rights_note for s in samples if s.rights_note})),
    )


def submit(job: TrainingJob, remote: RemoteTrainerPort) -> str:
    """Send the job to a training service. Refuses data that may not leave this machine."""
    _require_valid(job)
    if blocked := bound_to_this_machine(job.train.dataset.samples):
        raise InvalidInputError(f"samples may not leave this machine: {list(blocked)}")
    return remote.submit(to_document(job))


def collect(ticket: str, remote: RemoteTrainerPort) -> ModelArtifact | None:
    """The finished model, or None while the job runs."""
    return remote.fetch(ticket)


def export(artifact: ModelArtifact, target_format: str, store: ArtifactStorePort) -> ModelArtifact:
    """Convert a training checkpoint to an exchange format."""
    if artifact.format != "torch":
        raise InvalidInputError(f"cannot export from {artifact.format!r}")
    if target_format != "onnx":
        raise InvalidInputError(f"cannot export to {target_format!r}; known: ['onnx']")
    content = _training_code().to_onnx(artifact.spec, store.load(artifact.files[0]))
    digest = content_sha256((artifact.version, target_format))
    file = store.save(f"{artifact.name}-{digest[:12]}.onnx", content)
    source = f"{artifact.name}@{artifact.version}"
    run = replace(artifact.run, run_id=f"export-{digest[:12]}", kind="export", inputs=(source,))
    return replace(artifact, version=digest[:12], format=target_format, files=(file,), run=run)

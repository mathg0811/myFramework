"""Public entry point of the learning module. The fake learns the mean image value."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from visionarch_trial.modules.learning._ports import (
    ArtifactStorePort,
    RemoteTrainerPort,
    SampleReaderPort,
    TrackerPort,
)
from visionarch_trial.shared.errors import InvalidInputError
from visionarch_trial.shared.funcs.rights import bound_to_this_machine, strictest
from visionarch_trial.shared.funcs.serialize import content_sha256, to_document
from visionarch_trial.shared.types import (
    DatasetVersion,
    FileRef,
    Level,
    ModelArtifact,
    ModelSpec,
    Params,
    RunRecord,
    Stream,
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
    if not job.train.dataset.splits.get(job.train.train_split):
        problems.append(("train_split", "the split is empty"))
    if job.train.train_split == job.train.val_split:
        problems.append(("val_split", "training and validation use the same split"))
    return tuple(Verdict(Level.REJECT, "job", target, why) for target, why in problems)


def _require_valid(job: TrainingJob) -> None:
    if problems := check_job(job):
        raise InvalidInputError("; ".join(f"{p.target}: {p.reason}" for p in problems))


def train(
    job: TrainingJob,
    reader: SampleReaderPort,
    store: ArtifactStorePort,
    tracker: TrackerPort,
    resume_from: FileRef | None = None,
) -> ModelArtifact:
    """Train on this machine and return a finished model."""
    _require_valid(job)
    mean = json.loads(store.load(resume_from))["mean"] if resume_from else 0.0
    by_id = {sample.sample_id: sample for sample in job.train.dataset.samples}
    for epoch in range(job.train.epochs):
        values = [
            float(np.mean(stream.data))
            for sample_id in job.train.dataset.splits[job.train.train_split]
            for observation in reader.read(by_id[sample_id])
            for stream in observation.streams.values()
            if isinstance(stream, Stream) and not isinstance(stream.data, str)
        ]
        mean = float(np.mean(values))
        tracker.log(epoch, {"mean": mean})
    digest = content_sha256(job)
    file = store.save(f"{job.model.name}.torch", json.dumps({"mean": mean}).encode())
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
    content = store.load(artifact.files[0])
    file = store.save(f"{artifact.name}.{target_format}", content)
    digest = content_sha256((artifact.version, target_format))
    source = f"{artifact.name}@{artifact.version}"
    run = replace(artifact.run, run_id=f"export-{digest[:12]}", kind="export", inputs=(source,))
    return replace(artifact, version=digest[:12], format=target_format, files=(file,), run=run)

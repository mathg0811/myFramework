from dataclasses import replace

import pytest

from tests_helpers import IMAGE
from visionarch_trial.adapters.fakes import Cloud, Reader, Store, Tracker
from visionarch_trial.modules.data import DatasetPlan, IngestItem, build_version, ingest
from visionarch_trial.modules.learning import (
    TrainingJob,
    TrainSpec,
    check_job,
    collect,
    export,
    submit,
    train,
)
from visionarch_trial.shared.errors import DependencyFailureError, InvalidInputError
from visionarch_trial.shared.funcs.serialize import content_sha256, from_document
from visionarch_trial.shared.types import FileRef, HeadSpec, License, ModelSpec


def job(remote: bool = True) -> TrainingJob:
    items = tuple(
        IngestItem(f"s{i}", f"g{i}", (f"{i}.mp4",), remote_allowed=remote) for i in range(8)
    )
    data = build_version(
        ingest(items, Store()), (), DatasetPlan("d", "1", {"train": 0.6, "val": 0.4})
    )
    heads = (HeadSpec("person", "boxes"), HeadSpec("ball", "boxes"))
    model = ModelSpec("multi", "yolox-s", IMAGE, heads, params={"width": 0.5})
    spec = TrainSpec(data, "train", "val", {"person": 1.0, "ball": 2.0}, 2, 0, params={"lr": 1e-3})
    return TrainingJob(model, spec, "abc", {"torch": "2"})


@pytest.mark.contract
def test_same_job_gives_same_artifact_and_export_keeps_the_definition() -> None:
    store = Store()
    first = train(job(), Reader(), store, Tracker())
    assert first == train(job(), Reader(), store, Tracker())
    exported = export(first, "onnx", store)
    assert exported.spec == first.spec
    assert exported.version != first.version
    assert exported.run.inputs == (f"multi@{first.version}",)
    with pytest.raises(InvalidInputError):
        export(exported, "onnx", store)


@pytest.mark.contract
def test_remote_side_rebuilds_the_identical_job_from_the_document() -> None:
    cloud = Cloud()
    ticket = submit(job(), cloud)
    rebuilt = from_document(TrainingJob, cloud.documents[0])
    assert content_sha256(rebuilt) == content_sha256(job())
    assert collect(ticket, cloud) is None
    cloud.result = train(rebuilt, Reader(), Store(), Tracker())
    assert collect(ticket, cloud) == train(job(), Reader(), Store(), Tracker())


@pytest.mark.contract
def test_data_that_may_not_leave_is_never_submitted() -> None:
    cloud = Cloud()
    with pytest.raises(InvalidInputError):
        submit(job(remote=False), cloud)
    assert not cloud.documents


@pytest.mark.contract
def test_check_job_names_every_problem_and_corrupt_checkpoint_is_reported() -> None:
    good = job()
    assert not check_job(good)
    bad = replace(
        good,
        train=replace(good.train, loss_weights={"person": 1.0, "typo": 1.0}, val_split="train"),
    )
    assert {v.target for v in check_job(bad)} == {"loss_weights", "heads", "val_split"}
    store = Store()
    file = train(good, Reader(), store, Tracker()).files[0]
    store.files[file.uri] = b"changed"
    with pytest.raises(DependencyFailureError):
        train(good, Reader(), store, Tracker(), resume_from=file)


@pytest.mark.contract
def test_artifact_carries_the_strictest_rights() -> None:
    good = job()
    assert train(good, Reader(), Store(), Tracker()).license is License.UNKNOWN
    data = good.train.dataset
    free = tuple(replace(s, license=License.OPEN, rights_note="own video") for s in data.samples)
    mine = replace(good, train=replace(good.train, dataset=replace(data, samples=free)))
    result = train(mine, Reader(), Store(), Tracker())
    assert (result.license, result.license_notes) == (License.OPEN, ("own video",))
    weights = replace(good.model, weights=FileRef("w", "0" * 64, 1))
    assert train(replace(mine, model=weights), Reader(), Store(), Tracker()).license is (
        License.UNKNOWN
    )

"""The learning module with real PyTorch. Needs the ``train`` extra; CI runs it in its own job.

PyTorch is imported inside the tests, so collecting this file works without it.
"""

import hashlib
import io
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
from tests.fakes import Store, Tracker

from visionarch.modules.data import DatasetPlan, build_version
from visionarch.modules.learning import TrainingJob, TrainSpec, export, train
from visionarch.shared.errors import (
    DependencyFailureError,
    DependencyUnavailableError,
    InvalidInputError,
)
from visionarch.shared.types import (
    Clock,
    FileRef,
    Head,
    HeadSpec,
    Label,
    ModelSpec,
    Observation,
    Sample,
    Stream,
    StreamKind,
    StreamSpec,
    Timestamp,
)


def position(sample_id: str) -> tuple[int, int]:
    """Top left corner of the square of a sample."""
    digest = hashlib.sha256(sample_id.encode()).digest()
    return 4 + digest[0] % 40, 4 + digest[1] % 24


class Squares:
    """One frame per sample: a red or blue square on grey."""

    def read(self, sample: Sample) -> Iterator[Observation]:
        x, y = position(sample.sample_id)
        image = np.full((48, 64, 3), 100, np.uint8)
        image[y : y + 16, x : x + 16] = (220, 30, 30) if x % 2 else (30, 30, 220)
        t = Timestamp(0, Clock.MEDIA)
        yield Observation(sample.sample_id, 0, t, {"image": Stream(StreamKind.IMAGE, t, image)})


def make_job(epochs: int = 2, samples: int = 24) -> TrainingJob:
    names = [f"s{i}" for i in range(samples)]
    labels = []
    for name in names:
        x, y = position(name)
        box = {
            "xyxy_px": np.array([[x, y, x + 16.0, y + 16]]),
            "score": np.ones(1),
            "class_id": np.array([1 - x % 2]),
        }
        area = Head("vector", {"values": np.array([x / 40])})
        labels += [Label(name, 0, "square", Head("boxes", box), "human:a")]
        labels += [Label(name, 0, "where", area, "human:a")]
    spec = ModelSpec(
        "squares",
        "tiny_conv",
        (StreamSpec("image", StreamKind.IMAGE, (48, 64, 3)),),
        (
            HeadSpec("square", "boxes", ("red", "blue")),
            HeadSpec("where", "vector", (), {"size": 1}),
        ),
        params={"backbone": {"width": 16}},
    )
    data = build_version(
        tuple(Sample(n, n, (FileRef(n, "0" * 64, 1),)) for n in names),
        tuple(labels),
        DatasetPlan("d", "1", {"train": 0.8, "val": 0.2}),
    )
    options = {"lr": 3e-3, "batch_size": 8}
    train_spec = TrainSpec(
        data, "train", "val", {"square": 1.0, "where": 1.0}, epochs, 0, params=options
    )
    return TrainingJob(spec, train_spec, "abc", {})


def weights(store: Store, uri: str) -> dict[str, Any]:
    import torch

    state: dict[str, Any] = torch.load(io.BytesIO(store.files[uri]), weights_only=True)["network"]
    return state


@pytest.mark.train
def test_training_finds_the_squares_and_the_export_agrees() -> None:
    import torch

    from visionarch.modules.learning._funcs.loop import Trainer

    store, tracker, job = Store(), Tracker(), make_job(epochs=25, samples=80)
    trained = train(job, Squares(), store, tracker)
    first, last = tracker.rows[0][1], tracker.rows[-1][1]
    assert last["train/square"] < 0.3 * first["train/square"]
    exported = export(trained, "onnx", store)
    images = np.stack(
        [next(Squares().read(s)).streams["image"].data for s in job.train.dataset.samples[:6]]
    )
    batch = images.transpose(0, 3, 1, 2).astype(np.float32) / 255
    session = ort.InferenceSession(store.files[exported.files[0].uri])
    boxes, where = session.run(["square", "where"], {"images": batch})
    trainer = Trainer(job.model, {}, 0, 0)
    trainer.load(store.files[trained.files[0].uri], weights_only=False)
    with torch.no_grad():
        wanted = trainer.net.eval()(torch.from_numpy(batch))
    np.testing.assert_allclose(boxes, wanted[0].numpy(), atol=1e-2)
    np.testing.assert_allclose(where, wanted[1].numpy(), atol=1e-4)
    for sample, rows in zip(job.train.dataset.samples[:6], boxes, strict=True):
        best = rows[rows[:, 4:].max(axis=1).argmax()]
        x, y = position(sample.sample_id)
        np.testing.assert_allclose(best[:4], [x, y, x + 16, y + 16], atol=5)
        assert best[4:].argmax() == 1 - x % 2


@pytest.mark.train
def test_same_job_gives_the_same_weights() -> None:
    one, two = Store(), Store()
    assert train(make_job(), Squares(), one, Tracker()) == train(
        make_job(), Squares(), two, Tracker()
    )


@pytest.mark.train
def test_a_frozen_part_does_not_change_and_pretrained_weights_are_used() -> None:
    store = Store()
    first = train(make_job(), Squares(), store, Tracker())
    job = make_job()
    job = replace(
        job,
        model=replace(job.model, weights=first.files[0]),
        train=replace(
            job.train, freeze=("backbone", "square"), loss_weights={"where": 1.0}, seed=5
        ),
    )
    second = train(job, Squares(), store, Tracker())
    before, after = weights(store, first.files[0].uri), weights(store, second.files[0].uri)
    changed = {name for name, value in before.items() if not value.equal(after[name])}
    assert changed == {"heads.where.out.weight", "heads.where.out.bias"}


@pytest.mark.train
def test_a_finished_checkpoint_needs_no_more_epochs() -> None:
    store, tracker = Store(), Tracker()
    first = train(make_job(), Squares(), store, tracker)
    longer = make_job(epochs=3)
    train(longer, Squares(), store, tracker, resume_from=first.files[0])
    assert [epoch for epoch, _ in tracker.rows] == [0, 1, 2]


@pytest.mark.train
def test_mistakes_are_errors() -> None:
    store, job = Store(), make_job()
    broken = store.save("broken.pt", b"no checkpoint")
    with pytest.raises(DependencyFailureError):
        train(job, Squares(), store, Tracker(), resume_from=broken)
    for model in (
        replace(job.model, backbone="unknown"),
        replace(job.model, params={"backbone": {"typo": 1}}),
        replace(job.model, backbone="torchvision_resnet", params={"backbone": {"depth": 19}}),
        replace(job.model, inputs=(StreamSpec("image", StreamKind.IMAGE, (50, 64, 3)),)),
    ):
        with pytest.raises(InvalidInputError):
            train(replace(job, model=model), Squares(), store, Tracker())
    wrong = replace(job, train=replace(job.train, params={"learning_rate": 1}))
    with pytest.raises(InvalidInputError):
        train(wrong, Squares(), store, Tracker())


@pytest.mark.train
def test_a_checkpoint_of_another_model_and_a_missing_device_are_named() -> None:
    store, job = Store(), make_job(epochs=1)
    first = train(job, Squares(), store, Tracker())
    wider = replace(job, model=replace(job.model, params={"backbone": {"width": 32}}))
    with pytest.raises(InvalidInputError, match="does not fit"):
        train(wider, Squares(), store, Tracker(), resume_from=first.files[0])
    elsewhere = replace(job, train=replace(job.train, params={"device": "cuda:99"}))
    with pytest.raises(DependencyUnavailableError):
        train(elsewhere, Squares(), store, Tracker())


@pytest.mark.train
def test_a_torchvision_backbone_trains_and_exports() -> None:
    store, job = Store(), make_job(epochs=1, samples=8)
    job = replace(job, model=replace(job.model, backbone="torchvision_resnet", params={}))
    exported = export(train(job, Squares(), store, Tracker()), "onnx", store)
    session = ort.InferenceSession(store.files[exported.files[0].uri])
    found = session.run(None, {"images": np.zeros((1, 3, 48, 64), np.float32)})
    assert [value.shape for value in found] == [(1, 48, 6), (1, 1)]

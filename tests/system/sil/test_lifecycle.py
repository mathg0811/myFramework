"""The model-building flow: ordinary code that waits, continues, and never approves itself."""

from dataclasses import dataclass, field, replace

import pytest
from tests.contract_helpers import IMAGE, TWO_BOXES
from tests.fakes import (
    Cloud,
    CountMetric,
    LabelTool,
    Optimizer,
    PersonCodec,
    Reader,
    Runtime,
    Store,
    Tracker,
)

from visionarch.apps.lifecycle.flow import (
    LifecycleParts,
    LifecyclePlan,
    LifecycleState,
    Stage,
    approve,
    run_until_blocked,
)
from visionarch.modules.data import DatasetPlan, IngestItem, ReviewPlan, ingest
from visionarch.modules.evaluation import Limit
from visionarch.modules.inference import Predictor
from visionarch.modules.learning import TrainingJob, TrainSpec, train
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.funcs.serialize import from_document, to_document
from visionarch.shared.types import (
    DatasetVersion,
    EvaluationReport,
    HeadSpec,
    ModelArtifact,
    ModelSpec,
    OptimizePlan,
    ReviewItem,
)

pytestmark = pytest.mark.usefixtures("without_torch")


def make_job(data: DatasetVersion) -> TrainingJob:
    model = ModelSpec("det", "yolox-s", IMAGE, (HeadSpec("person", "boxes"),))
    return TrainingJob(model, TrainSpec(data, "train", "val", {"person": 1.0}, 1, 0), "abc", {})


@dataclass
class World:
    """Everything outside the process: files, the label tool, the cloud, released models."""

    cloud: Cloud | None = None
    saved: list[str] = field(default_factory=list)
    released: list[str] = field(default_factory=list)
    store: Store = field(default_factory=Store)
    tool: LabelTool = field(default_factory=LabelTool)

    def __post_init__(self) -> None:
        items = tuple(
            IngestItem(f"s{i}", f"g{i}", (f"{i}.mp4",), remote_allowed=True) for i in range(20)
        )
        samples = ingest(items, self.store)
        self.plan = LifecyclePlan(
            samples=samples,
            candidates=tuple(ReviewItem(s.sample_id, 0, 1.0, ("low score",)) for s in samples),
            earlier_labels=(),
            review=ReviewPlan(20, 1, 1),
            dataset=DatasetPlan("d", "1", {"train": 0.5, "val": 0.2, "test": 0.3}),
            test_split="test",
            job=make_job,
            optimize=OptimizePlan("fp16", "onnx"),
            tolerances={"person.xyxy_px": 0.5},
            limits=(Limit("coverage", higher_is_better=True, bound=1.0),),
        )
        self.parts = LifecycleParts(
            label_tool=self.tool,
            reader=Reader(),
            store=self.store,
            tracker=Tracker(),
            optimizer=Optimizer(),
            load=lambda model: Predictor(model, PersonCodec(), Runtime([TWO_BOXES])),
            metrics=(CountMetric(),),
            release=self.release,
            remote=self.cloud,
        )

    def release(self, model: ModelArtifact, report: EvaluationReport) -> None:
        self.released.append(model.version)

    def save(self, state: LifecycleState) -> None:
        self.saved.append(to_document(state))

    def command(self) -> Stage:
        """What `visionarch build` does: read the state file, run, save."""
        text = self.saved[-1] if self.saved else to_document(LifecycleState())
        state = from_document(LifecycleState, text)
        return run_until_blocked(state, self.plan, self.parts, self.save).stage


@pytest.mark.sil
def test_local_cycle_waits_for_people_twice() -> None:
    world = World()
    assert world.command() is Stage.WAIT_LABELS
    assert world.command() is Stage.WAIT_APPROVAL
    assert world.command() is Stage.WAIT_APPROVAL
    assert not world.released
    state = from_document(LifecycleState, world.saved[-1])
    assert approve(state, world.parts, world.save).stage is Stage.RELEASED
    assert len(world.released) == 1


@pytest.mark.sil
def test_remote_training_survives_a_restart_and_is_submitted_once() -> None:
    cloud = Cloud()
    world = World(cloud)
    assert world.command() is Stage.WAIT_LABELS
    for _ in range(3):
        assert world.command() is Stage.WAIT_TRAINING
    assert len(cloud.documents) == 1
    job = from_document(TrainingJob, cloud.documents[0])
    cloud.result = train(job, Reader(), world.store, Tracker())
    assert world.command() is Stage.WAIT_APPROVAL


@pytest.mark.sil
def test_failed_gate_cannot_be_approved() -> None:
    world = World()
    world.plan = replace(world.plan, limits=(Limit("ap", higher_is_better=True, bound=0.5),))
    world.command()
    assert world.command() is Stage.REJECTED
    with pytest.raises(InvalidInputError):
        approve(from_document(LifecycleState, world.saved[-1]), world.parts, world.save)
    assert not world.released


@pytest.mark.sil
def test_data_that_may_not_leave_ends_the_flow_before_anything_is_sent() -> None:
    cloud = Cloud()
    world = World(cloud)
    kept = tuple(replace(sample, remote_allowed=False) for sample in world.plan.samples)
    world.plan = replace(world.plan, samples=kept)
    world.command()
    assert world.command() is Stage.REJECTED
    assert not cloud.documents

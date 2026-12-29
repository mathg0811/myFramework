import pytest

from visionarch_trial.adapters.fakes import LabelTool, Store, one_box
from visionarch_trial.modules.data import (
    DatasetPlan,
    IngestItem,
    Purpose,
    ReviewPlan,
    build_version,
    check_use,
    collect_labels,
    ingest,
    request_labels,
    select_for_review,
)
from visionarch_trial.shared.errors import InvalidInputError
from visionarch_trial.shared.types import Label, License, ReviewItem

SHARES = {"train": 0.7, "test": 0.3}


def items(count: int, **rights: object) -> tuple[IngestItem, ...]:
    return tuple(IngestItem(f"s{i}", f"g{i // 2}", (f"{i}.mp4",), **rights) for i in range(count))  # type: ignore[arg-type]


@pytest.mark.contract
def test_groups_never_cross_splits_and_old_groups_keep_theirs() -> None:
    first = build_version(ingest(items(20), Store()), (), DatasetPlan("d", "1", SHARES))
    split_of = {i: name for name, ids in first.splits.items() for i in ids}
    assert all(split_of[f"s{i}"] == split_of[f"s{i + 1}"] for i in range(0, 20, 2))
    moved = {"train": 0.01, "test": 0.99}
    second = build_version(ingest(items(40), Store()), (), DatasetPlan("d", "2", moved, first))
    assert all(set(ids) <= set(second.splits[name]) for name, ids in first.splits.items())


@pytest.mark.contract
def test_human_label_beats_model_label_in_any_order() -> None:
    samples = ingest(items(1), Store())
    human = Label("s0", 0, "person", one_box(1), "human:a")
    model = Label("s0", 0, "person", one_box(2), "model:m@1")
    for labels in ((human, model), (model, human)):
        assert build_version(samples, labels, DatasetPlan("d", "1", SHARES)).labels == (human,)


@pytest.mark.contract
def test_rights_default_to_the_strictest() -> None:
    data = build_version(ingest(items(2), Store()), (), DatasetPlan("d", "1", SHARES))
    assert not check_use(data, Purpose.TRAIN)
    assert len(check_use(data, Purpose.TRAIN_REMOTE)) == 2
    assert len(check_use(data, Purpose.PUBLISH_MODEL)) == 2
    free = ingest(items(2, license=License.OPEN, remote_allowed=True), Store())
    open_data = build_version(free, (), DatasetPlan("d", "1", SHARES))
    assert not any(check_use(open_data, purpose) for purpose in Purpose)


@pytest.mark.contract
def test_selection_respects_budget_spread_and_labels_arrive_later() -> None:
    found = tuple(ReviewItem("a", seq, 1.0 - seq / 100) for seq in range(10))
    chosen = select_for_review((*found, ReviewItem("b", 0, 0.1)), ReviewPlan(3, 2, 5))
    assert [(c.sample_id, c.seq) for c in chosen] == [("a", 0), ("a", 5), ("b", 0)]
    tool = LabelTool()
    ticket = request_labels(chosen, tool)
    assert collect_labels(ticket, tool) is None
    assert len(collect_labels(ticket, tool) or ()) == 3


@pytest.mark.contract
def test_bad_input() -> None:
    with pytest.raises(InvalidInputError):
        ingest(items(1) + items(1), Store())
    with pytest.raises(InvalidInputError):
        build_version((), (), DatasetPlan("d", "1", {"train": 0.5}))
    with pytest.raises(InvalidInputError):
        request_labels((), LabelTool())

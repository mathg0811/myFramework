from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from visionarch.shared.core import (
    COCO17,
    SKELETONS,
    ConfigError,
    ContractViolation,
    Registry,
    Skeleton,
    TensorSpec,
    Timestamp,
    freeze_array,
)

pytestmark = pytest.mark.unit


class TestTimestamp:
    def test_seconds_since_same_clock(self) -> None:
        assert Timestamp(2_500_000_000, "cam0").seconds_since(Timestamp(500_000_000, "cam0")) == 2.0

    def test_different_clocks_are_not_comparable(self) -> None:
        with pytest.raises(ContractViolation):
            Timestamp(1, "cam0").seconds_since(Timestamp(0, "cam1"))

    @pytest.mark.parametrize(("t_ns", "clock"), [(1.5, "cam0"), (True, "cam0"), (1, "")])
    def test_invalid(self, t_ns: object, clock: str) -> None:
        with pytest.raises(ContractViolation):
            Timestamp(t_ns, clock)  # type: ignore[arg-type]


class TestTensorSpec:
    def test_normalizes_dtype_and_shape(self) -> None:
        spec = TensorSpec("x", [1, -1], "float32")  # type: ignore[arg-type]
        assert spec.dtype == np.dtype(np.float32)
        assert spec.shape == (1, -1)

    @pytest.mark.parametrize(("name", "shape"), [("", (1,)), ("x", (0,)), ("x", (-2,))])
    def test_invalid(self, name: str, shape: tuple[int, ...]) -> None:
        with pytest.raises(ContractViolation):
            TensorSpec(name, shape, np.float32)

    def test_check(self) -> None:
        spec = TensorSpec("x", (-1, 3), np.float32)
        spec.check(np.zeros((5, 3), np.float32))
        for bad in (
            np.zeros((5, 3), np.float64),
            np.zeros(3, np.float32),
            np.zeros((5, 4), np.float32),
        ):
            with pytest.raises(ContractViolation):
                spec.check(bad)


def test_freeze_array_is_zero_copy_read_only() -> None:
    original = np.arange(4)
    frozen = freeze_array(original)
    assert not frozen.flags.writeable
    assert np.shares_memory(frozen, original)
    assert original.flags.writeable  # the producer's array is untouched


class TestRegistry:
    def test_add_get_names(self) -> None:
        registry: Registry[Callable[[], int]] = Registry("factory")
        registry.add("one", lambda: 1)

        @registry.register("two")
        def _two() -> int:
            return 2

        assert registry.category == "factory"
        assert registry.get("one")() == 1
        assert registry.get("two") is _two
        assert registry.names() == ("one", "two")
        assert list(registry) == ["one", "two"]
        assert len(registry) == 2
        assert "one" in registry
        assert "three" not in registry

    def test_errors(self) -> None:
        registry: Registry[int] = Registry("number")
        registry.add("one", 1)
        with pytest.raises(ConfigError, match="already registered"):
            registry.add("one", 1)
        with pytest.raises(ConfigError, match="must not be empty"):
            registry.add("", 1)
        with pytest.raises(ConfigError, match="registered: one"):
            registry.get("missing")
        with pytest.raises(ConfigError, match="registered: none"):
            Registry[int]("empty").get("x")


class TestSkeleton:
    def test_coco17(self) -> None:
        assert SKELETONS.get("coco17") is COCO17
        assert COCO17.num_keypoints == 17
        assert len(COCO17.flip_pairs) == 8

    @pytest.mark.parametrize(
        ("keypoints", "edges"),
        [((), ()), (("a", "a"), ()), (("a", "b"), ((0, 2),)), (("a", "b"), ((1, 1),))],
    )
    def test_invalid(self, keypoints: tuple[str, ...], edges: tuple[tuple[int, int], ...]) -> None:
        with pytest.raises(ContractViolation):
            Skeleton(name="bad", keypoints=keypoints, edges=edges, flip_pairs=())

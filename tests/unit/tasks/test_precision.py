import numpy as np
import pytest

from visionarch.tasks.common.precision import precision_tag


@pytest.mark.parametrize(
    ("dtype", "tag"),
    [(np.float32, ""), (np.float16, "-fp16"), (np.float64, "-fp64"), (np.int8, "-int8")],
)
def test_precision_tag(dtype: type, tag: str) -> None:
    assert precision_tag(dtype) == tag

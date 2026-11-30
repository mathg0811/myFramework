from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from visionarch.core import Image, Observation, Timestamp


def make_image(h: int = 48, w: int = 64, t_ns: int = 0, value: int = 0) -> Image:
    return Image(t=Timestamp(t_ns, "cam0"), pixels=np.full((h, w, 3), value, np.uint8))


def make_observation(obs_id: int = 0, h: int = 48, w: int = 64, value: int = 0) -> Observation:
    image = make_image(h, w, t_ns=obs_id * 1_000_000, value=value)
    return Observation(obs_id=obs_id, source_id="test", t=image.t, streams={"cam0": image})


@pytest.fixture
def observation_factory() -> Callable[..., Observation]:
    return make_observation

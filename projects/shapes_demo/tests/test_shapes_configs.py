"""Every configuration of this project is readable by the framework."""

from pathlib import Path

import pytest

from visionarch.apps.ingest.main import IngestConfig
from visionarch.apps.lifecycle.config import BuildConfig
from visionarch.apps.run.config import RunConfig
from visionarch.apps.settings import File, load

KINDS: dict[str, type[File]] = {"build": BuildConfig, "ingest": IngestConfig}
CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


@pytest.mark.integration
@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_shipped_configurations_are_valid(path: Path) -> None:
    kind = KINDS.get(path.stem.split("_")[0], RunConfig)
    assert load(kind, path).schema_version == 1

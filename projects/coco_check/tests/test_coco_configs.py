"""Every configuration of this project is readable by the framework."""

from pathlib import Path

import pytest

from visionarch.apps.ingest.main import IngestConfig
from visionarch.apps.measure.main import EvaluateConfig
from visionarch.apps.settings import File, ModelFile, load

KINDS: dict[str, type[File]] = {
    "evaluate": EvaluateConfig,
    "ingest": IngestConfig,
    "yolox": ModelFile,
}
CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


@pytest.mark.integration
@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_shipped_configurations_are_valid(path: Path) -> None:
    assert load(KINDS[path.stem.split("_")[0]], path).schema_version == 1

"""Released models as numbered folders: ``<root>/<name>/<number>.json``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from visionarch.adapters.files import read_document, write_document
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.types import EvaluationReport, ModelArtifact


@dataclass(frozen=True, slots=True)
class Release:
    """A model with the report it was released on."""

    artifact: ModelArtifact
    report: EvaluationReport


class ModelRegistry:
    """Finds a model by ``name@number``."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def release(self, artifact: ModelArtifact, report: EvaluationReport) -> None:
        """Store under the next number; the same artifact is not released twice."""
        numbers = self._numbers(artifact.name)
        if any(self.get(f"{artifact.name}@{n}").version == artifact.version for n in numbers):
            return
        number = max(numbers, default=0) + 1
        write_document(self._root / artifact.name / f"{number}.json", Release(artifact, report))

    def get(self, reference: str) -> ModelArtifact:
        """The artifact of ``name@number``."""
        name, _, number = reference.partition("@")
        known = self._numbers(name)
        if not number.isdigit() or int(number) not in known:
            raise InvalidInputError(f"{reference!r} is not released; {name}: {known}")
        return read_document(Release, self._root / name / f"{number}.json").artifact

    def _numbers(self, name: str) -> list[int]:
        files = (self._root / name).glob("*.json")
        return sorted(int(path.stem) for path in files if path.stem.isdecimal())

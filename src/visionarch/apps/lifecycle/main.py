"""``visionarch build`` and ``visionarch build approve``."""

from __future__ import annotations

from pathlib import Path

from visionarch.adapters.files import read_document, write_document
from visionarch.apps.lifecycle.config import BuildConfig, make_parts, make_plan
from visionarch.apps.lifecycle.flow import LifecycleState, approve, run_until_blocked
from visionarch.apps.parts import Workshop
from visionarch.apps.settings import load
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.funcs.serialize import content_sha256, to_plain


def _require_same_config(config: BuildConfig, state: Path, used: Path) -> None:
    """A started build ignores later changes of finished stages, so any change is refused."""
    digest = content_sha256(config.model_dump(mode="json"))
    if not state.exists():
        write_document(used, digest)
    elif used.exists() and read_document(str, used) != digest:
        raise InvalidInputError(
            f"the configuration changed after this build began; give the experiment a new "
            f"data.version, or delete {state}"
        )


def main(path: str, approved: bool = False) -> dict[str, object]:
    """Continue from the state file, which stands beside the results of this experiment."""
    config = load(BuildConfig, path)
    workshop = Workshop(config.project, config.machine)
    name = f"{config.model.name}-{config.data.version}"
    file = workshop.root / f"{name}-state.json"
    _require_same_config(config, file, workshop.root / f"{name}-config.json")
    state = read_document(LifecycleState, file) if file.exists() else LifecycleState()

    def save(new: LifecycleState) -> None:
        write_document(file, new)

    parts = make_parts(config, workshop)
    if approved:
        state = approve(state, parts, save)
    else:
        state = run_until_blocked(state, make_plan(config), parts, save)
    return {
        "stage": str(state.stage),
        "ticket": state.ticket,
        "metrics": to_plain(state.report.metrics) if state.report else None,
        "verdicts": to_plain(state.verdicts),
        "state": str(Path(file)),
    }

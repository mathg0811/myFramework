"""``visionarch build`` and ``visionarch build approve``."""

from __future__ import annotations

from pathlib import Path

from visionarch.adapters.files import read_document, write_document
from visionarch.apps.lifecycle.config import BuildConfig, make_parts, make_plan
from visionarch.apps.lifecycle.flow import LifecycleState, approve, run_until_blocked
from visionarch.apps.parts import Workshop
from visionarch.apps.settings import load
from visionarch.shared.funcs.serialize import to_plain


def main(path: str, approved: bool = False) -> dict[str, object]:
    """Continue from the state file, which stands beside the results of this experiment."""
    config = load(BuildConfig, path)
    workshop = Workshop(config.project, config.machine)
    file = workshop.root / f"{config.model.name}-{config.data.version}-state.json"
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

# HANDOFF

Scope lock and deferred drift for the refactoring phases. Handoff notes for feature work stay on its GitHub issue
(`docs/WORKFLOW.md` §2).

- **Last Updated:** 2026-12-27
- **Current Status:** Phase R0 is complete and the R1 inventory is written. The 21 `unknown` items have no answers yet.

## 1. Next Objective (Scope Lock)
- **Goal:** Finish Phase R1: get the developer's answers for `STATE/LEGACY_INVENTORY.md` §E, starting with U6 and U13–U15.
  Then draft `contracts/analysis.md` for approval (Phase R2).
- **Allowed Paths:** `STATE/**`, `docs/DECISIONS.md`; from the contract draft on, `contracts/analysis.md`.
- **Forbidden Paths:** `src/**` and `packages/**` until the `analysis` contract is approved; protected paths without approval
  (canonical list in `tests/architecture/check_merge_policy.py`).

## 2. Deferred Drift / Notes (`DEFER`)
| Location | Symptom / Item | Git Issue |
| :--- | :--- | :--- |
| `STATE/LEGACY_INVENTORY.md` §C | 13 known defects and weaknesses, not fixed in R0 | #68 (C6), #74 (C12); others not filed |
| `contracts/_shared.md` §1–§2 | Error names and time units differ from this repository's; settle before the first contract (`docs/DECISIONS.md`, Open Questions) | — |
| `src/visionarch/apps/` | No `apps/<app>/{main,flow}.py` split yet: `cli.py`, `build.py`, `config/`, and `bench/` sit directly in `apps/` | — |
| `src/visionarch/apps/bench/{system,environment}.py` | Hardware and process probes belong in `adapters/` | — |
| `src/visionarch/*/py.typed` | `SRC_LAYOUT_ALLOWLIST` rejects `py.typed` at the package root, so each layer or module has its own; mypy accepts this, other type checkers were not tested. Propose allowing the root marker upstream | — |
| `src/visionarch/shared/core/__init__.py` and other `__init__.py` re-exports | Decide the public surface per module with its contract (R2) | — |

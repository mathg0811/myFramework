# HANDOFF

Scope lock and deferred drift for the refactoring phases. Handoff notes for feature work stay on its GitHub issue
(`docs/WORKFLOW.md` §2).

- **Last Updated:** 2026-12-29
- **Current Status:** Phase R0 is complete and the R1 inventory is written. The 21 `unknown` items have no answers yet.

## 1. Next Objective (Scope Lock)
- **Goal:** Developer approval of the target architecture (`docs/ARCHITECTURE.md`) and of the contract drafts
  (`projects/contract_trial/contracts/`), Phase R2. `STATE/LEGACY_INVENTORY.md` §E is still unanswered.
- **Allowed Paths:** `STATE/**`, `docs/**`; contract drafts and their trial in `projects/contract_trial/**`.
- **Forbidden Paths:** `src/**` and `packages/**` until all target contracts are approved; protected paths without approval
  (canonical list in `tests/architecture/check_merge_policy.py`).

## 2. Deferred Drift / Notes (`DEFER`)
| Location | Symptom / Item | Git Issue |
| :--- | :--- | :--- |
| `STATE/LEGACY_INVENTORY.md` §C | 13 known defects and weaknesses, not fixed in R0 | #68 (C6), #74 (C12); others not filed |
| `contracts/_shared.md` §1–§2 | Error names and time units differ from this repository's; settle before the first contract (`docs/DECISIONS.md`, Open Questions) | — |
| `src/visionarch/apps/` | No `apps/<app>/{main,flow}.py` split yet: `cli.py`, `build.py`, `config/`, and `bench/` sit directly in `apps/` | — |
| `src/visionarch/apps/bench/{system,environment}.py` | Hardware and process probes belong in `adapters/` | — |
| `src/visionarch/shared/core/__init__.py` and other `__init__.py` re-exports | Decide the public surface per module with its contract (R2) | — |

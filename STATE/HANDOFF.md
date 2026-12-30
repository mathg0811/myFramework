# HANDOFF

Scope lock and deferred drift for the refactoring phases. Handoff notes for feature work stay on its GitHub issue
(`docs/WORKFLOW.md` §2).

- **Last Updated:** 2026-12-30
- **Current Status:** Phase R3 runs provisionally (D-064) on PR 111: the target contracts are implemented beside the earlier
  code. Evidence: `projects/shapes_demo/README.md` and `projects/coco_check/README.md`.

## 1. Next Objective (Scope Lock)
- **Goal:** The developer's review of PR 111, then the move of the volleyball project to the new structure.
- **Allowed Paths:** the new modules, adapters, and apps (list: status note of `docs/ARCHITECTURE.md`), `contracts/**`,
  `tests/**`, `docs/**`, `STATE/**`, `projects/{shapes_demo,coco_check}/**`.
- **Forbidden Paths:** the earlier code, `packages/**`, and `projects/volleyball_pose/**` until the developer decides on
  their removal or move.

## 2. Deferred Drift / Notes (`DEFER`)
| Location | Symptom / Item | Git Issue |
| :--- | :--- | :--- |
| `STATE/LEGACY_INVENTORY.md` §C | 13 known defects and weaknesses, not fixed in R0 | #68 (C6), #74 (C12); others not filed |
| `src/visionarch/modules/learning/` | Examples of a dataset are kept in memory, and no checkpoint is saved during training | — |
| `src/visionarch/adapters/ort_runtime.py` | An FP16 file with FP32 inputs and outputs is refused, because the precision is read from the inputs only | — |
| `src/visionarch/shared/types.py` | 481 lines; split it by subject before adding types (limit 500) | — |
| `packages/visionarch-data/tests/` | Five tests read `projects/volleyball_pose/venues/`, so they fail without `projects/`. Ends with the move of that project | — |
| `src/visionarch/apps/` | No `apps/<app>/{main,flow}.py` split yet: `cli.py`, `build.py`, `config/`, and `bench/` sit directly in `apps/` | — |
| `src/visionarch/apps/bench/{system,environment}.py` | Hardware and process probes belong in `adapters/` | — |
| `src/visionarch/shared/core/__init__.py` and other `__init__.py` re-exports | Decide the public surface per module with its contract (R2) | — |

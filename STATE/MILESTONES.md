# Refactoring Milestones (Path A, In-Place Modernization)

Owner of the status, exit criteria, and evidence of refactoring phases R0–R3 (D-057). Product milestones M0–M6 stay in
[`docs/ROADMAP.md`](../docs/ROADMAP.md). Rules: [`docs/LEGACY_MIGRATION.md`](../docs/LEGACY_MIGRATION.md).

> **Top-Down Lock:** Do NOT begin micro code cleanup (500-line splits, helper refactoring, etc.) for a Phase until the
> preceding Phase is approved by a human.

## Milestone Summary
| Phase | Goal | Status | Completed | Reference |
| :--- | :--- | :--- | :--- | :--- |
| **R0** | Path A selected, harness v0.3.0 adopted, four-layer layout, green CI baseline | `DONE` | 2026-12-27 | Branch `chore/r0-adopt-arch-harness`; D-057 – D-060 |
| **R1** | Macro flow and module map + `STATE/LEGACY_INVENTORY.md`, with every `unknown` item answered by a human | `IN PROGRESS` | — | Inventory written; 0 of 21 `unknown` items answered |
| **R2** | Contract, thin `api.py` facade, and characterization tests, one module at a time; pilot: `analysis` | `PLANNED` | — | — |
| **R3** | Clean the internals of contract-locked modules; remove temporary overrides; prune `baseline.json` | `PLANNED` | — | — |

---

## R0 — Path Selection & Investigation Scope Lock
- **Exit Criteria:**
  - [x] The end-to-end runtime flow is explainable -> Path A (In-Place) selected
  - [x] Existing code placed in the four layers under `src/visionarch/`; `packages/*` changed in import paths only (D-058)
  - [x] Non-baselinable gates clean: `SRC_LAYOUT_ALLOWLIST`, `TEST_INTEGRITY`, `NO_SHADOW_TOOL_CONFIGS`, `NO_UTF8_BOM`
  - [x] Temporary per-file `ruff` overrides added for limits the existing code already exceeded
  - [x] Pre-existing architecture violations frozen with `python -m tests.architecture.baseline --generate`
- **Verification Evidence:**
  - **Legacy tests:** all 670 test cases of `01b31fd` still exist. 662 pass on CPU; 8 moved to `tests/system/hil/` (6 GPU,
    2 fetched-model). All 900 assertions are kept; one was added in place of a conditional skip.
  - **Full suite (Windows, CPU):** 705 passed, 0 skipped, 8 deselected (HIL): 662 legacy + 43 harness tests, including 90 in
    `packages/*/tests`. Coverage 98 % overall, 99 % for `visionarch.shared.core`.
  - **Per layer, zero skips:** architecture 73, unit 459, contract 65, integration 15, SIL 3.
  - **Logic unchanged:** the syntax trees of all 117 Python files in `src/`, `packages/`, and `projects/` equal `01b31fd` once
    module paths and docstrings are normalized; the only difference is `__version__`, moved to `apps/version.py`.
  - **Static gates:** `ruff`, `mypy --strict` (172 files), and import-linter (7/7 kept) pass; 12 architecture gates pass with
    zero stale baseline entries.
  - **Frozen debt:** 11 fingerprints and 2 line ceilings (`flight.py` 567, `results.py` 703) in `tests/architecture/baseline.json`.
  - **Not run in R0:** HIL tests (no GPU build of ONNX Runtime and no `yolox-nano` files in the environment used).
- **Human approval** is the developer's merge of the R0 pull request; an agent never merges it (protected paths).
- **Deviations from the template procedure:**
  - No temporary `mypy` override was added: `mypy --strict` already passed for all existing code, and `ignore_errors` would
    have weakened D-025.
  - The directory of the `perception` candidate keeps its name `tasks`; renaming waits for its contract.

## R1 — Macro Boundary Map & Operational Knowledge Preservation (NO Micro Code Edits)
- **Exit Criteria:**
  - [x] Entry points, sequence flow, 7 module candidates, and adapter boundaries identified (`STATE/LEGACY_INVENTORY.md` §A,
    `docs/ARCHITECTURE.md` §2–§4)
  - [x] `STATE/LEGACY_INVENTORY.md` written: 20 `keep`, 13 `change`, 0 `delete`, 21 `unknown`
  - [ ] **Human answers for 100% of the 21 `unknown` items** (0 answered; U6 and U13–U15 first)
  - [ ] Migration order after the pilot finalized (ranked by churn frequency and blast radius); the pilot is `analysis` (D-057)

## R2 — Characterization Tests & Contract Lock One Module at a Time (Repeat per Module)
- **Target module:** `analysis`
- **Exit Criteria:**
  - [ ] Error names and time units reconciled with `contracts/_shared.md` (`docs/DECISIONS.md`, Open Questions)
  - [ ] `contracts/analysis.md` drafted with the `keep` items K4 and K14 and the answers to U6 and U13–U15, and approved by a human
  - [ ] Thin `src/visionarch/modules/analysis/api.py` + `__init__.py` facade delegating to the existing implementation
  - [ ] Characterization tests in `tests/contracts/test_analysis_contract.py` (`@pytest.mark.contract`), all CI gates passing

## R3 — Implement/Migrate Contract-Locked Module & Verify (Repeat per Module)
- **Target module:** `analysis`
- **Exit Criteria:**
  - [ ] File read moved out of `flight.py`; `flight.py` at or below 500 lines; approved `change` items C1 and C8 handled
  - [ ] This module's temporary `ruff` overrides removed; all gates passing
  - [ ] `python -m tests.architecture.baseline --prune` run; zero stale entries with `python -m tests.architecture --strict-stale`
  - [ ] Isolated Reviewer Mode A `PASS` and human verification of real-world behavior

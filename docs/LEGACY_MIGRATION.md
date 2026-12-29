# Legacy Refactoring & Operational Knowledge Preservation Guide

Use this guide when migrating an existing project into this architecture or recovering a runaway/corrupted codebase.
Core principle: **"Discard polluted structure, but never silently lose a single piece of hard-won operational knowledge — exception handling, retries, thresholds, logging, alerts, and safety behaviors."**

## 1. Choose a Migration Path & Phase R0 Setup
1. **Path A — In-Place Modernization:** When the app's end-to-end runtime flow can still be clearly explained.
   - **Concrete Phase R0 sequence (so CI passes on day 1 without micro edits):**
     1. Place legacy packages inside the single project package under `src/<pkg>/modules/<legacy_mod>/` (never as a second sibling package under `src/` or at the repository root).
     2. Add temporary, per-module `[[tool.mypy.overrides]]` (`ignore_errors = true`) and `[tool.ruff.lint.per-file-ignores]` entries in `pyproject.toml` strictly scoped to the legacy module paths (to be deleted per module in Phase R3).
     3. Fix any non-baselinable violations (`SRC_LAYOUT_ALLOWLIST`, `TEST_INTEGRITY`, `NO_SHADOW_TOOL_CONFIGS`, `NO_UTF8_BOM`), then run `uv run python -m tests.architecture.baseline --generate` once to snapshot pre-existing architecture debt into `tests/architecture/baseline.json`.
     4. Open the R0 PR for human approval (`pyproject.toml` and `tests/architecture/baseline.json` are protected paths).
   - **Ratchet guardrails:** `--generate` refuses to run once `baseline.json` exists. As legacy debt is removed in Phase R3, remove the module's temporary `pyproject.toml` overrides and tighten monotonically via `uv run python -m tests.architecture.baseline --prune` (which deletes `baseline.json` automatically once empty), verifying zero stale entries with `uv run python -m tests.architecture --strict-stale`. If a legacy file must be renamed or split before Phase R3 cleanup, update its `baseline.json` key explicitly in a human-reviewed PR.
2. **Path B — Clean-Room Migration:** When runaway drift is so severe that even the current runtime flow cannot be reliably explained.
   - Separate the **Discovery Session** from the **Implementation Session**. The Discovery Session extracts contract drafts, `STATE/LEGACY_INVENTORY.md`, and I/O samples; the Implementation Session builds the clean target architecture strictly from those three artifacts rather than reading polluted legacy code.

## 2. First Priority: Operational Knowledge Inventory (`STATE/LEGACY_INVENTORY.md`)
Before moving or simplifying any module, write `STATE/LEGACY_INVENTORY.md` cataloging hidden **exception handling, retries, thresholds, safety `hold-last` behaviors, logging, and alerts** with evidence (commits, comments, issues) and classify every entry into four buckets:

| Location (`file:line`) | Behavior Summary | Evidence (Commit / Comment / Issue) | Classification (`keep/change/delete/unknown`) | Target Location (Contract / ADR) |
| :--- | :--- | :--- | :--- | :--- |
| e.g. `src/<pkg>/modules/ctrl/legacy.py:88` | Hold previous sensor value (`hold-last`) for 200ms on packet drop | Commit `a1b2c3` (transient hardware dropout) | `keep` | `contracts/ctrl.md` §5 |

- **`unknown` entries:** NEVER delete unilaterally; batch them and **ask a human**.
- **`keep` entries:** Formally specify them in the new `contracts/<m>.md` under invariants, error semantics, or safety behaviors (a safety `hold-last` explicitly written into a contract is NOT an unauthorized workaround, preventing `Reviewer Mode B` from later mistaking it for ad-hoc patching).
- **`delete` entries:** Remove only after human approval confirms the behavior was pure band-aid clutter.

## 3. Role Division & Phase R2 Contract Lock (Coder vs. Reviewer vs. Human)
In this repository the order of work follows `AGENTS.md` §5; the facade below applies only to a module that keeps its legacy
implementation.
- **Coder:** Maintains `STATE/MILESTONES.md` (created from the upstream refactoring template) and executes Phase R0 -> R1 -> R2 -> R3 sequentially.
  - **Phase R2 (Strangler Fig Facade):** To satisfy `CONTRACT_SPEC_ALIGNMENT` before Phase R3 internal cleanup, create `contracts/<m>.md`, a **thin `src/<pkg>/modules/<m>/api.py` facade delegating to the legacy implementation**, and characterization tests in `tests/contracts/test_<m>_contract.py` marked `@pytest.mark.contract`.
- **Reviewer (Mode B):** Audits each Phase's deliverables (macro boundaries, `STATE/LEGACY_INVENTORY.md` completeness, contract/characterization alignment) and blocks premature micro code edits before the prior Phase is approved.
- **Three mandatory human checkpoints:**
  1. **Contract approval:** Does the contract reflect real domain requirements?
  2. **Resolving `unknown` items:** Is this undocumented field operational experience?
  3. **Milestone verification:** Does it behave properly in the real target environment and match project direction?

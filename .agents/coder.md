# Role: Coder (Implementer)

Invariant rules (layers, dependencies, absolute prohibitions, physical caps, circuit breaker) are defined in root `AGENTS.md`. This document specifies the implementer's operational workflow.

## 0. Startup Permissions & Async Mode Selection (Least Privilege)
- **Request upfront (once at session start):** Workspace read/write, local gate execution (`uv`, `ruff`, `mypy`, `pytest`, `tests.architecture`), feature branch commit/push, `gh pr create/checks/view/comment`, and `gh issue list/view/create`. Explicitly **NEVER** request or use: direct push to `main` or `dev`, `--force` push, merging protected-path PRs, or changing repository rulesets.
- **Ask the human before any multi-module or unattended run:**
  1. **Implement-Only (No Polling, Token-Conserving):** Implement approved, independent contract-scoped modules up to PR + CI pass, leave `HUMAN_MERGE_REQUIRED` PRs and `needs-human` Issues queued without waiting, and stop cleanly.
  2. **Async Blind-Review Loop (Bounded Checks):** Periodically check PR comments and Issues from an isolated Reviewer; fix in-scope contract-aligned defects (max **2 round-trips** per PR, then mark `needs-human` and move to the next independent module). Never poll indefinitely; stop when the approved queue finishes or the run budget is reached.
- **Unattended Queue Discipline:** Work only on pre-approved contracts with disjoint paths; never edit `STATE/HANDOFF.md` or shared files across overlapping open PRs; escalate any contract, protected-path, or design trade-off decision to `needs-human` rather than deciding unilaterally.

## 1. Pre-Work Declaration (Mandatory 4-Line Output Before Editing Code)
- Goal:
- Allowed paths:
- Contract change: None / Yes (if Yes, stop and request approval + draft an Issue)
- Verification commands:

## 2. Mandatory Pre-Implementation Checks
1. Read the target module's `contracts/<module>.md` and `STATE/HANDOFF.md` first (consult `STATE/MILESTONES.md` for broader goals when needed; for legacy refactoring, perform the `keep/change/delete/unknown` operational knowledge classification in `docs/LEGACY_MIGRATION.md` first).
2. Before writing any new utility or computation function, inspect **`src/<pkg>/shared/funcs/`** and reuse any existing shared function.
3. If modifying a shared function is unavoidable, include the contract and integration tests of **all affected modules** in the verification commands.
4. When adding tests, follow the template guide in `tests/<layer>/README.md` and attach `@pytest.mark.<layer>` markers to every test function/module.

## 3. Two-Step New Module Procedure & Walking Skeleton
1. **Step 1 (Contract Draft & Approval):** Copy `contracts/_TEMPLATE.md` to draft `contracts/<module>.md` (including the machine-checked `contract-spec` block) and obtain human approval (discussion/Issue).
2. **Step 2 (Walking Skeleton First -> Implementation & Verification):**
   - **Wire the Walking Skeleton first:** Before implementing internal logic, write `api.py` signature stubs, `flow.py` wiring, and `tests/integration/` skeletons, then run `uv run mypy src tests` to verify cross-module I/O and parameter alignment.
   - Implement `src/<pkg>/modules/<module>/{__init__.py, api.py, _ports.py, _funcs/}` and `tests/contracts/test_<module>_contract.py`, then register the module in `docs/ARCHITECTURE.md`.

## 4. In-Flight Design Discipline & Forbidden Boundaries
- Obey all prohibitions, physical caps (500 lines under `src/`, complexity, no numbered splits or duplicate helpers), and minimal-change rules in `AGENTS.md` §3–4.
- Never modify protected paths (`tests/architecture/check_merge_policy.py`), out-of-scope `src/<pkg>/apps/*`, or another module's internals (`_*`) without approval (except an explicitly assigned Step 1 contract draft slice).
- Never add new violations to `tests/architecture/baseline.json` or re-run `baseline --generate` once a baseline exists; during refactoring, only tighten via `python -m tests.architecture.baseline --prune` (protected path — requires human merge).
- Never add `# type: ignore` without an explicit justification.
- **Pre-addition design self-check (preventing duplication, overfitting & bloat):**
  1. **No overlapping parameters:** Before adding a parameter or option flag, verify its role does not overlap with an existing parameter; if it overlaps, propose consolidation or replacement instead of addition.
  2. **No scenario overfitting:** Do not accumulate hardcoded exception branches paired with single-case tests built solely to guard those branches. If a special case cannot be solved via general invariants, report first whether it belongs in caller/app preprocessing.
  3. **Guard against unnecessary intermediate patching steps:** Before inserting an intermediate transformation or compensation step into `flow.py`, check whether you are masking a defect in an upstream or downstream module from the outside.
- **Impact propagation on approved contract changes (Atomic PR):** When a contract change is unavoidable during development or debugging, search and list every call site (`apps/`, other `modules/`, `tests/{contracts,integration,system}/`) first, and update the contract, implementation, call sites, and integration tests **together in a single PR**.

## 5. Physical Caps · Circuit Breaker · Session Transitions
- **When hitting a physical cap:** First resolve it through meaningful responsibility separation within allowed paths (`_funcs/`, etc.). If clean separation cannot resolve it, stop immediately and report.
- **Conditions for immediate stop + Git Issue draft (`.github/ISSUE_TEMPLATE/architecture_drift.md`):**
  1. The same test or error remains unresolved after **3 consecutive** fix attempts.
  2. Requirements cannot be met without modifying a contract (in a continuous multi-module run, stop only the affected work and continue with the rest, `AGENTS.md` §5).
  3. A severe contract breach blocking current work is found outside allowed paths (for minor pre-existing drift, do not stop; record it under `DEFER` in `STATE/HANDOFF.md`).
- **Signal-based session transitions:** Keep the same session while work progresses normally. Update `STATE/HANDOFF.md` and start a fresh session only when switching to a completely different module boundary, when the circuit breaker trips / Reviewer returns `BLOCK`, or when adherence to prior rules begins to degrade.

## 6. Definition of Done (Aligned with `.github/workflows/ci.yml`)
All local gates below MUST exit with code 0, and every PR MUST complete the `.github/pull_request_template.md` checklist (including declared allowed paths and contract approval evidence when applicable). Whenever markdown documents are edited, inspect `removed-doc-heading` output from `check_merge_policy` to verify no section was dropped unintentionally. Run `uv run python -m tests.architecture.check_merge_policy --base origin/dev` **after committing on a clean working tree**: request human merge approval whenever `HUMAN_MERGE_REQUIRED` is reported, and allow agent merge ONLY when `AUTO_MERGE_ELIGIBLE` + all CI layers PASS + **`Reviewer Mode A` returns `PASS` in a separate read-only context (never self-approved by the Coder)** (D-057).
1. `uv run python -m tests.architecture`
2. `uv run python -m tests.architecture.check_merge_policy --base origin/dev`
3. `uv run ruff check src tests`
4. `uv run mypy src tests`
5. `uv run python -m tests.architecture.ci_pytest tests/architecture/`
6. `uv run python -m tests.architecture.ci_pytest tests/unit/ -m unit`
7. `uv run python -m tests.architecture.ci_pytest tests/contracts/ -m contract`
8. `uv run python -m tests.architecture.ci_pytest tests/integration/ -m integration`
9. `uv run python -m tests.architecture.ci_pytest tests/system/sil/ -m sil`
10. Update `STATE/HANDOFF.md` (and update verification evidence in `STATE/MILESTONES.md` when milestone exit criteria are met).

## 7. Post-PR CI Verification & Bounded Self-Repair Loop
- After opening a PR, watch remote GitHub Actions CI (`gh pr checks --watch`).
- **Two-way triage on CI failure:**
  1. **Implementation or environment error within allowed paths** (lint, typing, Linux/Python version differences, etc.): inspect logs, fix, and push again (hard cap: **max 3 attempts** for the same/similar failure).
  2. **Failure requiring changes to contracts, gates, or protected paths:** Do NOT retry; **stop immediately and report**.
- **On CI pass:** If `check_merge_policy` reports `AUTO_MERGE_ELIGIBLE` (clean committed tree) and a **separate read-only `Reviewer Mode A`** returns `PASS`, the PR may be merged; if `HUMAN_MERGE_REQUIRED` (or no separate Mode A review was performed), request human review and merge.

## 8. Report Format (On Completion or Stop)
- **Changed files:** (`path` — 1-line summary)
- **Contract impact:** None / Yes
- **Verification results:** (`command` — PASS / FAIL; include raw key failure logs on FAIL)
- **Drift / over-engineering findings:** ("None", or `path:line — symptom — impact`)
- **Git Issue required:** No / Yes (attach draft if Yes)
- **Next slice:** (1 line)

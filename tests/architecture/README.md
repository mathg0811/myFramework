# Architecture Fitness Functions (`tests/architecture/`)

This directory contains **Architecture Fitness Functions** that use Python `ast` static analysis to continuously verify **repository topology, contract alignment, and test integrity** (rather than runtime behavior).

## Execution Model (Preventing Pytest Self-Hosting Bypasses)
- **Standalone Runner:** `uv run python -m tests.architecture [--strict-stale]` — runs every gate directly without pytest or `conftest.py` and exits with code 1 on any unbaselined violation or malformed `baseline.json` (executed before pytest in CI). If an optional `tests/architecture/baseline.json` has resolved or reduced entries, prints a prune notice (and exits 1 when `--strict-stale` is passed).
- **Legacy Baseline Ratchet CLI:** `uv run python -m tests.architecture.baseline --generate` (Phase R0 one-time legacy snapshot; refuses to overwrite an existing `baseline.json`) and `--prune` (monotonic tightening; never adds new violations and deletes `baseline.json` when empty). `SRC_LAYOUT_ALLOWLIST`, `TEST_INTEGRITY`, `NO_SHADOW_TOOL_CONFIGS`, and `NO_UTF8_BOM` are strictly non-baselinable, and `tests/architecture/baseline.json` is a protected path requiring human merge.
- **CI Zero-Skip Wrapper:** `uv run python -m tests.architecture.ci_pytest <args>` — exits with code 1 if any non-HIL suite fails, collects 0 tests, or has **1 or more skipped tests**.
- **Merge Policy Checker:** `uv run python -m tests.architecture.check_merge_policy --base origin/dev` — canonical source of protected paths (defined in `check_merge_policy.py`) and deleted markdown headings (`removed-doc-heading`). Outputs `AUTO_MERGE_ELIGIBLE` only on a clean committed tree with >= 1 non-protected changed file; outputs `HUMAN_MERGE_REQUIRED`, `NOT_ELIGIBLE_UNCOMMITTED_CHANGES`, or `NO_CHANGES_NOT_ELIGIBLE` otherwise.
- `test_boundaries.py` shares the exact same gate registry (`_registry.py`) and baseline evaluator (`_baseline.py`) as the standalone runner so no gate can be accidentally omitted.

## Coder Agent Guidelines
- On failure, follow the `Remediation:` instruction printed by the gate first.
- NEVER weaken or bypass these tests. If an exception is genuinely needed, open a Git Issue using `.github/ISSUE_TEMPLATE/architecture_drift.md` for approval.

## Enforced Checks (`_registry.py`, `_checks.py`, `_contract_checks.py`)
1. **Single Package & Layout Allowlist (Non-Baselinable):** Allows only a single package (`src/<pkg>/`) and the four layers (`apps`, `modules`, `adapters`, `shared`), requires packages under `modules/` not starting with `_` (ignoring stale empty/`__pycache__`-only directories), and forbids code beyond docstrings and `__future__` imports in package-root and 4-layer container `__init__.py` files.
2. **Normalized Import Graph, Cycle & Local Escape-Hatch Checks:** Resolves relative imports and `from <pkg>.modules import b` to block layer violations, circular dependencies (DFS), `apps`/other modules -> `modules/*/_*`, and imports of repo-root local packages/modules (`toolbox/`, etc.).
3. **Env, External I/O, `print()`, and Dynamic Execution Bans:** Blocks `os.environ`/`os.getenv` (including aliases) in `modules/`, `adapters/`, and `shared/`; blocks `print()` and `importlib`/`__import__`/`os.system`/`os.popen` in `modules/` and `shared/`; blocks external I/O libraries and built-in `open()` / `io.open()` / `Path(...).open()` in `modules/`, `shared/`, and `apps/*/flow.py` (while allowing pure stdlib `urllib.parse`, `urllib.error`, `http.HTTPStatus`, and domain methods like `valve.open()`).
4. **Exception Swallowing & `# noqa` Bypass Bans:** Blocks multi-statement broad `except` without re-raise, `contextlib.suppress`, `# noqa`, and file-level `# ruff: noqa`.
5. **Mechanical Contract Verification:** Cross-checks `contracts/<m>.md` `contract-spec` JSON blocks (`version` SemVer, `errors` defined in `shared/errors.py`, `exports`, `functions` params, mandatory `param_types`, defaults, return types, no `*args`/`**kwargs`, no public symbol reassignment, `dataclasses` including `shared/types.py`), `__init__.py` `__all__`, and existence of contract tests (at least one `test_*`).
6. **Test Integrity Gate (Non-Baselinable):** Enforces **per-function** layer markers (`@pytest.mark.*` / `pytestmark`), bans broad `pytest.raises(Exception)`, blocks non-HIL `skip`/`skipif`/`importorskip`/`xfail`, bans `pytest_plugins` in `conftest.py`, and enforces a `conftest.py` hook allowlist (`pytest_addoption`, `pytest_configure` only).
7. **Bloat, Numbered Split, Duplication, Shadow-Config & UTF-8 Brakes:** Blocks single files > **500 lines under `src/`** (intentionally scoped to `src/` only — test suites and static analyzer modules under `tests/` legitimately aggregate many test cases and AST helpers), `part_0`-style or consecutive numbered sibling filenames (allowing `sha_256.py`), duplicate names colliding with `shared/funcs/` or cross-module `_funcs/` helpers sharing identical normalized AST bodies, shadow tool config files (`ruff.toml`/`mypy.ini`/`pytest.ini`/`tox.ini`/`setup.cfg`, non-baselinable), and UTF-8 BOM or non-UTF-8 files (non-baselinable).
8. **Self-Check Regression Suite (`test_gate_self_checks.py`):** Verifies evasion attacks are blocked, Baseline Ratchet anti-abuse rules hold, and legitimate code patterns do not trigger false positives using temporary repositories.

## Known Boundaries of Static Gates (Owned by Reviewer Mode A)
To avoid high false-positive rates and excessive maintenance overhead, the items below are explicitly owned by **Reviewer Mode A and human PR review** rather than brittle AST checks (rationale: ADR-0002 of the upstream harness, `sw-arch-agent-harness` v0.3.0):
- Loosening of numerical tolerances (`atol`/`rtol`)
- Hollow or tautological assertion tests
- `hold-last` workarounds hidden inside narrow exception types (`except ValueError:`)
- Copy-pasted helper code with renamed functions and minor syntactic edits

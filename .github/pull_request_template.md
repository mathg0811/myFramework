Closes #

## 1. Change Summary (Contracts · I/O · Schemas)
- **Goal:**
- **Contract (`contracts/*`, `core` Protocols) or persistent schema (`schema_version`) change:** None / Yes (state breaking impact and version if Yes)

## 2. Structural Impact Check (2-Minute Reviewer Checkpoint)
- **Declared allowed paths:** (paste from the 4-line declaration)
- **Contract approval evidence (if applicable):** (issue, decision ID, or "N/A")
- **Newly added dependencies / branches / parameters:** ("None" if none)
- **Removed or simplified items:** ("None" if none)
- **Allowed-path compliance:** Confirmed no edits outside declared allowed paths

## 3. Independent Verification Evidence (Anti-Tautology Check)
> Do not rely solely on green checks; give at least one concrete independent input -> expected output or error.
- **Representative input -> expected output / error verified:**
- **Local gate results:**
  - [ ] `uv run python -m tests.architecture`
  - [ ] `uv run python -m tests.architecture.check_merge_policy --base origin/dev` (verdict: )
  - [ ] `uv run ruff format --check . && uv run ruff check .`
  - [ ] `uv run mypy && uv run lint-imports`
  - [ ] `uv run python -m tests.architecture.ci_pytest` (`architecture`, `unit`, `contracts`, `integration`, `sil`)
  - [ ] `uv run pytest` (includes `packages/*/tests`)
- **Remaining limitations / follow-ups:** ("None" if none)

## Definition of Done
- [ ] Tests added or updated, including contract tests for any Protocol change
- [ ] CI green
- [ ] Owning documents updated in this PR (source-of-truth map in `AGENTS.md` §8)
- [ ] New decisions recorded in `docs/DECISIONS.md`
- [ ] English only

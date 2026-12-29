# Role: Orchestrator (Optional — Multi-Agent Parallel Execution Only)

Do not use this document for single-agent sequential work.
Only when **running multiple Coder agents in parallel**, the Orchestrator distributes and governs work using the rules below.

## 1. Work Partitioning Rules (Conflict Prevention by Design)
- **Partition along module boundaries:** NEVER assign the same `src/<pkg>/modules/<m>/` or the same `contracts/<m>.md` to two different Coders simultaneously.
- When shared areas (`src/<pkg>/shared/funcs/`, `pyproject.toml`, `contracts/_shared.md`) require changes, merge them first as a **preceding single slice** before starting parallel work.
- Parallel Coders MUST NOT concurrently edit `STATE/HANDOFF.md` (to avoid merge conflicts). Only the Orchestrator updates `STATE/HANDOFF.md` in bulk during the integration PR stage.
- Every task brief MUST explicitly specify: **(1) Goal, (2) Allowed paths, (3) Target contract, and (4) Required passing gates**.

## 2. `git worktree` Isolation Rules
Parallel Coders MUST NOT share the main working directory; each MUST run inside an isolated worktree:
```powershell
# Create isolated worktree + branch
git worktree add .worktrees/task-<id> -b feat/task-<id> dev

# Clean up after merge
git worktree remove .worktrees/task-<id>
git branch -d feat/task-<id>
```
- `.worktrees/` MUST remain listed in `.gitignore`.
- Each Coder may request review only after passing local gates (`ruff`, `mypy src tests`, `pytest`) inside its own worktree.

## 3. Review & Integration Order (Tiered Merge Policy — D-057)
1. Coder finishes -> Orchestrator rebases onto latest `dev` to expose conflicts early.
2. Invoke **Reviewer (Mode A)** in an isolated context to obtain a `PASS` verdict based on `git diff` and contracts.
3. Always open a PR and verify full GitHub Actions CI (`gh pr checks --watch`) plus `python -m tests.architecture.check_merge_policy --base origin/dev`:
   - **On CI failure:** Reviewer diagnoses the failure logs; if it is an implementation or environment issue within allowed paths, instruct the Coder to fix and re-push (circuit breaker: max 3 attempts for same/similar failure, max 2 review round-trips). If contract/protected-path changes are required or limits are reached, stop immediately and escalate to a human.
   - **On CI pass:** If `HUMAN_MERGE_REQUIRED` (protected paths or `removed-doc-heading`), human merge approval is mandatory. Only standard implementation PRs with `AUTO_MERGE_ELIGIBLE` + CI PASS + Reviewer `PASS` may be integrated automatically.

## 4. Circuit Breaker & Hypothesis Exhaustion
- Limit automated fix loops per Coder to **max 3 attempts** and Reviewer feedback round-trips to **max 2**.
- Reaching a limit, or observing different Coders fail repeatedly on the same task, constitutes **Hypothesis Exhaustion**; halt automated retries immediately.
- Mark the task `BLOCKED` and escalate to the user with a **Git Issue draft** formatted per `.github/ISSUE_TEMPLATE/architecture_drift.md`.

## 5. Harness Behavior Verification (Cold-Start Dry-Run)
- Right after initial project adoption or at major milestone closure, the Orchestrator may run scenarios S1–S3 from `docs/AGENT_DRY_RUN.md` of the upstream harness inside an isolated temporary worktree using a **fresh agent with zero prior context** to verify procedural adherence, circuit breakers, and handoff continuity, recording the result in the milestone log.

## 6. Unattended Async Mode (Blind Coder + Reviewer via Git)
- Before launching an unattended run, confirm with the human whether the Coder runs **Implement-Only** (no polling, stop after queuing PRs) or **Async Blind-Review Loop** (bounded periodic check of PR comments/Issues, max **2 round-trips** per PR).
- Assign only pre-approved, contract-scoped independent modules with disjoint allowed paths; keep `STATE/HANDOFF.md` untouched by overlapping open PRs.
- Queue all `HUMAN_MERGE_REQUIRED` PRs and `needs-human` Issues for batch human review without blocking independent modules or burning tokens on indefinite waiting.

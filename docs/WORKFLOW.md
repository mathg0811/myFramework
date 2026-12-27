# Workflow

Owner of: how work moves from an idea to a release — work units, issues, branches, commits, pull requests, CI,
merges, releases, incidents, and repository settings. Rules for the code itself are in [`ENGINEERING.md`](ENGINEERING.md).

## 1. Work Units
| Unit | Lives in | Rule |
|------|----------|------|
| Milestone | Defined in [`ROADMAP.md`](ROADMAP.md); mirrored as a GitHub milestone `M<n> — <title>` whose description only links to the roadmap | Ends with a release (§6) |
| Issue | GitHub Issues | One concern per issue; every issue belongs to a milestone; large themes use an epic with sub-issues |
| Pull request | GitHub | Implements one issue; targets `dev` |

## 2. Issues
- Title uses a Conventional Commit type prefix: `feat(core): ...`, `docs: ...`, `chore: ...`.
- Body: the **Task** issue template ([`.github/ISSUE_TEMPLATE/task.md`](../.github/ISSUE_TEMPLATE/task.md)) owns the structure.
- **Issues are living records**: keep the description and checklist current. When scope drifts, close the issue with a note
  and open a new one rather than letting it grow.
- **Handoff**: unfinished work gets a comment with what is done, what is next, blockers, and the branch.
- Closing keywords (`Closes #N`) fire only when a PR merges into the default branch (`dev`), evaluated at merge time.
  If one does not fire, close the issue manually and reference the PR.

### 2.1 Working on an issue
1. Pick an open issue of the current milestone ([`ROADMAP.md`](ROADMAP.md)); read its latest handoff comment.
2. Read the owning documents for the area you touch (source-of-truth map in [`AGENTS.md`](../AGENTS.md) §8) and the
   failure modes it must handle ([`FAILURE_MODES.md`](FAILURE_MODES.md)).
3. Create the branch from the latest `dev` (§3).
4. If a contract changes, update `ARCHITECTURE.md` first or in the same PR (ER-1).
5. Write or extend the contract and unit tests, then implement against the design principles (`ENGINEERING.md` §1).
6. Run every check locally ([`ENVIRONMENT.md` §3](ENVIRONMENT.md#3-toolchain)).
7. Open a PR with the template; fill in the Definition of Done; update the issue checklist.
8. Merge after green CI and approval (§5); record new decisions in [`DECISIONS.md`](DECISIONS.md).

## 3. Branching (Git-Flow, D-007)
| Branch | Created from | Merges into | Rules |
|--------|--------------|-------------|-------|
| `main` | — | — | Release tags (`vX.Y.Z`) only. No direct pushes; protected |
| `dev` | `main` | — | Default and integration branch. PR + green CI required; protected |
| `feature/<issue#>-<slug>` | `dev` | `dev` | One issue = one branch. Squash merge |
| `release/vX.Y.0` | `dev` | `main` + `dev` | Feature freeze; bug fixes and docs only. Tag after merge |
| `hotfix/vX.Y.Z-<slug>` | `main` | `main` + `dev` | Must include a record in `docs/troubleshooting/` |

AI agent session branches (e.g. `claude/*`) are treated as `feature/*` branches and PR into `dev`. After a merge the
head branch is deleted automatically (§7), so the next task restarts the branch from the latest `dev`. Never force-push
or rewrite history on a branch someone else may have pulled.

## 4. Commits
- Conventional Commits: `feat`, `fix`, `docs`, `test`, `refactor`, `ci`, `perf`, `chore`; reference the issue (`(#N)`).
- A commit leaves the tree green (format, lint, types, tests).

## 5. Pull Requests, CI, and Merging
- PR description and the **Definition of Done** checklist are owned by the PR template
  ([`.github/pull_request_template.md`](../.github/pull_request_template.md)); every PR fills it in.
- **CI** ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs on every PR and push to `main` / `dev`:
  `lint` (architecture gates, merge-policy classification, format, lint, type check, import contracts) and `test` (each test
  layer with zero skips, then the full suite with coverage gates) on Linux and Windows.
  Required checks: `lint`, `test (ubuntu-latest)`, `test (windows-latest)`.
- **GPU workflow** (`.github/workflows/gpu.yml`): on the self-hosted laptop runner, only by manual dispatch or the
  `gpu-test` label; never required for merging (setup: `ENVIRONMENT.md` §2.1).
- **Merge**: squash merge into `dev` after green CI. An agent merges its own PR only when `check_merge_policy --base origin/dev`
  reports `AUTO_MERGE_ELIGIBLE` and a separate read-only Reviewer Mode A returns `PASS` (D-057), **unless** the PR
  changes a `core` contract or a structural principle, adds an ADR, takes a decision with no clear default, publishes a
  release to `main`, or deletes data — those wait for the developer. Never force-push; to move work onto a new base,
  start a new branch and cherry-pick.

## 6. Releases
- Each milestone M*n* (n ≥ 1) ends with a release `v0.<n>.0`. M0 (documentation only) has no release (D-024).
- Procedure:
  1. A release-preparation PR into `dev` sets the version to `0.<n>.0` and adds the `CHANGELOG.md` entry.
  2. A release PR `dev` → `main` (merge commit, not squash). When stabilization fixes are needed first, a
     `release/v0.<n>.0` branch is cut from `dev` instead, and fixes land there.
  3. Tag `v0.<n>.0` on `main` and publish a GitHub release from the changelog entry.
  4. The next PR into `dev` sets the version to `0.<n+1>.0.dev0` and marks the next milestone active.
- Between releases the package version on `dev` is `0.<n>.0.dev0` for the milestone in progress.
- SemVer. Breaking interface changes are allowed during `0.x` but must be listed in `CHANGELOG.md` (created at the first release).

## 7. Repository Settings
Configured by the developer in GitHub (an agent cannot change them):
| Setting | Value |
|---------|-------|
| Default branch | `dev` |
| Ruleset `protect-main-dev` (targets `main`, `dev`) | Require a pull request (approvals = 0 while working solo — GitHub does not allow approving your own PR); require status checks `lint`, `test (ubuntu-latest)`, `test (windows-latest)`; block force pushes; restrict deletions |
| Automatically delete head branches | On |
| Milestones | `M0` … `M6`, mirroring [`ROADMAP.md`](ROADMAP.md) |

Re-enable required approvals when collaborators join, and revisit the self-hosted runner's security (D-008).

## 8. Incidents
- Troubleshooting records: `docs/troubleshooting/YYYY-MM-DD-<slug>.md` with symptom, root cause, fix, prevention.
- A production-style bug on a release goes through a `hotfix/*` branch.

## 9. Conformance Reviews (D-047)
Autonomous work is checked against the original design before drift accumulates.
- **When**: at each milestone boundary; after about five PRs merged since the last review; before merging a PR that
  changes a `core` contract or a layer.
- **Checklist**: VISION philosophy and portfolio goals; P1–P6; DP-1 – DP-9; ER-1 – ER-6; documents vs. code (a failure
  mode, contract, or rule described as built must exist in code, or be marked planned or accepted).
- **Record**: `docs/reviews/YYYY-MM-DD.md` — scope (PRs and commits covered), what holds with evidence (file or test),
  drift found with alternatives and a recommendation, and the issues opened for it.
- **For the developer**: a short summary in their language plus a visual overview of the main architecture changes and
  measured results since the last review (diagram and numbers, not prose only).

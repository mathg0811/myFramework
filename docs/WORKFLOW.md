# Workflow

How work moves from an idea to a release. Engineering rules for the code itself are in [`ENGINEERING.md`](ENGINEERING.md).

## 1. Work Units
| Unit | Lives in | Rule |
|------|----------|------|
| Milestone | Defined in [`ROADMAP.md`](ROADMAP.md); mirrored as a GitHub milestone named `M<n> — <title>` whose description is only a link to the roadmap section | Ends with a release (§5) |
| Issue | GitHub Issues | One concern per issue; every issue belongs to a milestone; large themes use an epic with sub-issues |
| Pull request | GitHub | Implements one issue; targets `dev` |

## 2. Issues
- Title uses a Conventional Commit type prefix: `feat(core): ...`, `docs: ...`, `chore: ...`.
- Body: Background, Tasks (checklist), Acceptance criteria, Dependencies.
- **Issues are living records**: keep the description and checklist current. When scope drifts, close the issue with a note
  and open a new one rather than letting it grow.
- **Handoff**: unfinished work gets a comment with what is done, what is next, blockers, and the branch.
- Closing keywords (`Closes #N`) fire only when a PR merges into the default branch (`dev`), evaluated at merge time.
  If one does not fire, close the issue manually and reference the PR.

## 3. Branching (Git-Flow, D-007)
| Branch | Created from | Merges into | Rules |
|--------|--------------|-------------|-------|
| `main` | — | — | Release tags (`vX.Y.Z`) only. No direct pushes; protected |
| `dev` | `main` | — | Default branch and integration branch. PR + green CI required; protected |
| `feature/<issue#>-<slug>` | `dev` | `dev` | One issue = one branch. Squash merge |
| `release/vX.Y.0` | `dev` | `main` + `dev` | Feature freeze; bug fixes and docs only. Tag after merge |
| `hotfix/vX.Y.Z-<slug>` | `main` | `main` + `dev` | Must include a record in `docs/troubleshooting/` |

AI agent session branches (`claude/*` or similar) are treated as `feature/*` branches and PR into `dev`.

Branch protection for `main` and `dev`: require a pull request and passing status checks; required approvals = 0 while
working solo (GitHub does not allow approving your own PR). Re-enable approvals when collaborators join.

## 4. Commits and Pull Requests
- Commit messages follow Conventional Commits: `feat`, `fix`, `docs`, `test`, `refactor`, `ci`, `perf`, `chore`.
- PR description: linked issue (`Closes #N`), changes, self-review checklist, testing.
- **Definition of Done** for every PR:
  - [ ] Tests added or updated, including contract tests for any Protocol change
  - [ ] CI green
  - [ ] Owning documents updated in the same PR (see the source-of-truth map in `AGENTS.md`)
  - [ ] New decisions recorded in `docs/DECISIONS.md`
  - [ ] English only

## 5. Releases
- Each milestone ends with `release/v0.<n>.0` → merge to `main` → tag `v0.<n>.0` → merge back to `dev`.
- SemVer. Breaking interface changes are allowed during `0.x` but must be listed in `CHANGELOG.md` (created at the first release).

## 6. Incidents
- Troubleshooting records: `docs/troubleshooting/YYYY-MM-DD-<slug>.md` with symptom, root cause, fix, prevention.
- A production-style bug on a release goes through a `hotfix/*` branch.

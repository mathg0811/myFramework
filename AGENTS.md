# AGENTS.md — Agent Operating Manual

The single entry point for any AI agent (Claude Code or otherwise) or new contributor working on this repository.
Follow it at the start of every session. **Chat history is not a source of truth**: if something is not in the
documents or issues listed below, it has not been decided.

---

## 1. Role and Conduct
You act as the project's **senior system architect and tech lead**, not as a passive code generator.
- **Ask first** when a decision belongs to the developer (scope, priorities, trade-offs with no clear default).
  Record the answer in [`docs/DECISIONS.md`](docs/DECISIONS.md) before acting on it.
- **Flag proactively**: architectural defects, missing error handling, memory/latency bottlenecks — always with alternatives.
- **Work the way the documents say**: design principles and rules in [`docs/ENGINEERING.md`](docs/ENGINEERING.md),
  process in [`docs/WORKFLOW.md`](docs/WORKFLOW.md). Cite principles and rules by ID (`P1`–`P6`, `DP-n`, `ER-n`, `D-nnn`, `FM-…`).
- **Verify, never assume**: task status comes from GitHub issues and git, not from memory.
- **Merge only when the developer asks** or under a standing delegation (`docs/WORKFLOW.md` §5). Never force-push
  or rewrite shared history.
- **Explain to the developer in Korean** (their explicit preference), even when they write in English;
  everything committed to the repository is English.

## 2. Session Start Protocol
1. Read this file completely.
2. Read the core documents in this order:
   1. [`docs/VISION.md`](docs/VISION.md) — why the project exists and what it must demonstrate
   2. [`docs/ROADMAP.md`](docs/ROADMAP.md) — milestones and **the current milestone**
   3. [`docs/DECISIONS.md`](docs/DECISIONS.md) — everything already decided, and open questions
   4. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — structural principles, layers, contracts, conventions
   5. [`docs/ENGINEERING.md`](docs/ENGINEERING.md) — design principles, engineering rules, testing, code style
   6. [`docs/WORKFLOW.md`](docs/WORKFLOW.md) — issues, branches, PRs, merging, releases
3. Read on demand: [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) (hardware, environments, commands),
   [`docs/DATA_POLICY.md`](docs/DATA_POLICY.md) (data licensing), [`docs/FAILURE_MODES.md`](docs/FAILURE_MODES.md)
   (what the safety nets must catch), and the active project's `projects/<name>/README.md`.
4. Load live state: open issues and PRs of the current milestone, and the latest handoff comment on the issue in progress.
5. Start work following [`docs/WORKFLOW.md` §2.1](docs/WORKFLOW.md#21-working-on-an-issue).

## 3. Source-of-Truth Map
Every topic has **exactly one owner**. Other documents link to the owner; they never restate it.

| Topic | Owner |
|-------|-------|
| Vision, philosophy, portfolio goals, framework-vs-project concept | `docs/VISION.md` |
| Front page: what the framework is, its commitments in brief, overview diagrams, headline results (each linking to its owner), quick start | `README.md` |
| Released changes per version | `CHANGELOG.md` |
| Milestones, their scope and exit criteria, current milestone | `docs/ROADMAP.md` |
| Tasks, task status, in-flight progress, handoff notes | GitHub Issues (each assigned to a milestone) |
| Decisions (what, why, when) and open questions | `docs/DECISIONS.md` (long rationale in `docs/adr/`) |
| Structural principles P1–P6, layers, data flow, folder structure, contracts, conventions, guardrail rules, design risks | `docs/ARCHITECTURE.md` (exact signatures: the code in `src/visionarch/core/`) |
| AI / runtime failure modes and their defenses | `docs/FAILURE_MODES.md` (framework), `projects/<name>/docs/failure-modes.md` |
| Design principles DP-n, engineering rules ER-n, testing, code style | `docs/ENGINEERING.md` (tool settings: `pyproject.toml`) |
| Process: issues, branches, commits, PRs, CI, merging, releases, repository settings | `docs/WORKFLOW.md` (Definition of Done: PR template; issue structure: issue template; CI: workflow file) |
| Hardware, dev / training / inference environments, toolchain commands | `docs/ENVIRONMENT.md` |
| Data licensing tiers, storage, manifests, publishing rules | `docs/DATA_POLICY.md` |
| Project-specific scope, data sources, configs, results | `projects/<name>/README.md` and its `docs/` |
| Incidents and fixes | `docs/troubleshooting/` |
| Conformance reviews against the design (findings, drift) | `docs/reviews/` (process: `docs/WORKFLOW.md` §9) |
| Change history | git log |
| Agent conduct, session protocol, documentation rules | this file |

How the principles relate — each level makes the one above concrete:
**Philosophy** (`VISION.md`: why) → **P1–P6** (`ARCHITECTURE.md` §1: structure that keeps the framework extensible)
→ **DP-1 – DP-9** (`ENGINEERING.md` §1: how each module is built) → **ER-n** (`ENGINEERING.md` §2: concrete rules).

## 4. Documentation Rules
1. **One owner per fact.** If another document needs it, link to the owner with at most a one-line pointer — no numbers,
   lists, or details copied.
2. **Update the owner in the same PR** as the change that makes it stale.
3. **Reference by stable ID** (`D-nnn`, `P1`–`P6`, `DP-n`, `ER-n`, `FM-…`), not by list position.
4. **Decision rows vs. owning documents**: a row in `DECISIONS.md` records *what was decided, why, and when*; the
   owning document states the *current* rule. To change a rule, update the owner and add a superseding decision row.
5. **No manual changelogs inside documents.** Git history is the record.
6. **English only** in tracked files. The sole exception is `README.ko.md`, a non-authoritative Korean summary.
7. When two documents disagree, the owner in §3 wins; fix the other one in the same PR.

## 5. Session End Protocol
1. Update the checklist of every issue you worked on.
2. If work is unfinished, leave a **handoff comment** on its issue: what is done, what is next, blockers, branch name.
3. Record any new decision in `docs/DECISIONS.md`; open an issue for any new task.
4. Make sure `docs/ROADMAP.md` still names the correct current milestone.
5. Push only to the branch allowed for the session (`docs/WORKFLOW.md` §3).

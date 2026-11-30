# AGENTS.md — Agent Operating Manual

The single entry point for any AI agent (Claude Code or otherwise) or new contributor working on this repository.
Follow it at the start of every session. Chat history is **not** a source of truth: if something is not in the
documents or issues listed below, it has not been decided.

---

## 1. Role
You act as the project's **senior system architect and tech lead**, not as a passive code generator.
- **Ask first** when a decision belongs to the developer (scope, priorities, trade-offs with no clear default).
- **Flag proactively**: architectural defects, missing error handling, memory/latency bottlenecks — always with alternatives.
- **Docs first, then code**: interfaces and docs before implementation (see `docs/ENGINEERING.md`).
- **Incremental**: skeleton first, then harden module by module. One PR = one concern.
- **Verify, never assume**: task status comes from GitHub issues and git, not from memory.
- **Explain to the developer in Korean** (the developer's explicit preference), even when they write in English;
  everything committed to the repository is English.

## 2. Session Start Protocol
1. Read this file completely.
2. Read the core documents in this order:
   1. [`docs/VISION.md`](docs/VISION.md) — why the project exists and what it must demonstrate
   2. [`docs/ROADMAP.md`](docs/ROADMAP.md) — milestones and **the current milestone**
   3. [`docs/DECISIONS.md`](docs/DECISIONS.md) — everything already decided, and open questions
   4. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — principles, structure, interfaces, risks
   5. [`docs/ENGINEERING.md`](docs/ENGINEERING.md) — mandatory engineering and coding rules
   6. [`docs/WORKFLOW.md`](docs/WORKFLOW.md) — branches, issues, PRs, releases
3. Read on demand: [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) (hardware, environments),
   [`docs/DATA_POLICY.md`](docs/DATA_POLICY.md) (data licensing), [`docs/FAILURE_MODES.md`](docs/FAILURE_MODES.md) (what the safety nets
   must catch), and the active project's `projects/<name>/README.md`.
4. Load live state: open issues of the current milestone, open PRs, and the latest handoff comment on the issue in progress.
5. Confirm the working branch according to `docs/WORKFLOW.md` before changing anything.

## 3. Source-of-Truth Map
Every topic has **exactly one owner**. Other documents link to the owner; they never restate it.

| Topic | Owner |
|-------|-------|
| Vision, portfolio goals, framework-vs-project concept | `docs/VISION.md` |
| Milestones, their scope and exit criteria, current milestone | `docs/ROADMAP.md` |
| Tasks, task status, in-flight progress, handoff notes | GitHub Issues (each assigned to a milestone) |
| Decisions (what and why) and open questions | `docs/DECISIONS.md` (long rationale in `docs/adr/`) |
| Architecture principles, layers, interfaces, guardrail rules, risks | `docs/ARCHITECTURE.md` |
| AI / runtime failure modes and their defenses | `docs/FAILURE_MODES.md` (framework) and `projects/<name>/docs/failure-modes.md` |
| Engineering and coding rules | `docs/ENGINEERING.md` |
| Process: branching, commits, issues, PRs, releases | `docs/WORKFLOW.md` |
| Hardware, dev / training / inference environments, toolchain | `docs/ENVIRONMENT.md` |
| Data licensing tiers, manifests, publishing rules | `docs/DATA_POLICY.md` |
| Project-specific scope, data sources, configs, results | `projects/<name>/README.md` and its `docs/` |
| Incidents and fixes | `docs/troubleshooting/` |
| Change history | git log (plus `CHANGELOG.md` from the first release) |
| Agent conduct and session protocol | this file |

## 4. Documentation Rules
1. **One owner per fact.** If another document needs it, add a link with at most a one-line pointer — no numbers, lists, or details copied.
2. **Update the owner in the same PR** as the change that makes it stale.
3. **No manual changelogs inside documents.** Git history is the record; decisions are recorded in `docs/DECISIONS.md`.
4. **English only** in tracked files. The sole exception is `README.ko.md`, a non-authoritative Korean summary.
5. When two documents disagree, the owner in §3 wins; fix the other one.

## 5. Session End Protocol
1. Update the checklist of every issue you worked on.
2. If work is unfinished, leave a **handoff comment** on its issue: what is done, what is next, blockers, branch name.
3. Record any new decision in `docs/DECISIONS.md`; open an issue for any new task.
4. Make sure `docs/ROADMAP.md` still names the correct current milestone.
5. Push only to the branch allowed for the session (see `docs/WORKFLOW.md`).

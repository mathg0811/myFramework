# AGENTS.md — Agent Operating Manual

The single entry point for any AI agent (Claude Code or otherwise) or new contributor working on this repository.
Follow it at the start of every session. **Chat history is not a source of truth**: if something is not in the
documents or issues listed below, it has not been decided.

- **§0–§5** are invariant architecture rules from `sw-arch-agent-harness` v0.3.0. They apply regardless of session
  length or model changes.
- **Active rules live only in `AGENTS.md`, `.agents/`, and `contracts/`** (§5). Every other document is reference material;
  where it disagrees with these files, these files win.
- **§6–§10** are this project's conduct, session, and documentation rules.

## 0. Required Reading Index by Task
- Implementation & debugging: `.agents/coder.md` + target `contracts/<mod>.md` + `STATE/HANDOFF.md`
- Review, scoped/full audit & recovery: `.agents/reviewer.md` (Mode A / Mode B)
- Parallel multi-agent execution: `.agents/orchestrator.md` (unused for single-agent sequential work)
- Architecture & test standards: `docs/ARCHITECTURE.md`, `tests/<layer>/README.md`, `STATE/MILESTONES.md`
- Legacy refactoring & operational knowledge preservation: `docs/LEGACY_MIGRATION.md`, `STATE/LEGACY_INVENTORY.md`, `STATE/MILESTONES.md`

## 1. Three-Tier Layer Principle (Single Package `src/<pkg>/` + Flat 1-Level Contracts)
Only a single project package directory (`src/<pkg>/`, here `src/visionarch/`) is allowed under `src/`, and only the four layers below are allowed inside it:
- `apps/<app>/`: [App] Requirement fulfillment, **the sole boundary for environment variable and configuration loading**, adapter assembly (`main.py`), and module orchestration (`flow.py`). Domain computation is prohibited.
- `modules/<mod>/`: [Module] Independent unit whose highest source of truth is `contracts/<mod>.md`.
  - `api.py`: Public entry point (mechanically verified 1:1 against the contract's `contract-spec` block). `__init__.py` MUST re-export only contracted symbols via `__all__`.
  - `_funcs/`: Module-private internal functions (MUST NOT be imported by apps or other modules).
  - `_ports.py`: Structural `Protocol` definitions required from external adapters (when needed).
- `adapters/<adp>/`: Isolates everything in Tier 4 of §2: external I/O, DBs, hardware, stateful runtimes, dependencies shared by several modules, and separate applications. Provides its own named output DTOs.
- `shared/`: [Shared] Pure `errors.py`, `types.py`, `logging.py`, and `funcs/`. Domain policy and external I/O are prohibited.
- Submodule contracts are prohibited.
- **Migration state:** existing code sits in these layers, but its internals do not follow every rule yet. Known violations are
  frozen in `tests/architecture/baseline.json` and may only shrink. `packages/*` are separate distributions (D-059).

## 2. Dependency & Duplication Prevention Rules
- Allowed direction: `apps` -> `modules` / `adapters` -> `shared` (direct `modules <-> adapters` imports, circular module dependencies, and `apps -> modules/*/_*` imports are prohibited).
- Environment variables (`os.environ`, `os.getenv`): MUST be read only at `apps/` entry points and injected as an immutable `Config`. Direct reads inside `modules/`, `adapters/`, or `shared/` are prohibited.
- External I/O (`sqlite3`, `urllib`, `requests`, `socket`, `subprocess`, file writes, etc.): Allowed ONLY in `adapters/` (and config file loading in `apps/*/config.py`). Direct calls inside `modules/`, `shared/`, or `apps/*/flow.py` are prohibited.
- **External dependency tiers:** Keep the core small and prefer market-standard libraries over own implementations. The tier decides where a dependency may be used:
  - **Tier 1 — `contracts/`, `shared/`, and Config:** only the standard library and neutral numeric/data types (e.g. `numpy` arrays). Framework types (`torch`, `cv2`, `onnxruntime`, cloud SDKs) MUST NOT leak into them.
  - **Tier 2 — market-standard pure computation** (`numpy`, `scipy`, and the pure image/geometry functions of `cv2` such as `resize`, `warpAffine`, `cvtColor`): used directly in `modules/*/_funcs/`, without a wrapper adapter. I/O functions of the same library (`cv2.VideoCapture`, `imread`, `VideoWriter`, etc.) are Tier 4.
  - **Tier 3 — a heavy framework used by a single module** (e.g. `torch` used only by the training module): the module itself is the unit of replacement. Allowed inside that module only when all three hold: (1) the public contract does not expose it, (2) it is isolated as an optional extra or a separate package, (3) the module is its only owner. When a second module needs it, it moves to Tier 4 immediately.
  - **Tier 4 — shared by two or more modules, stateful or a runtime, external I/O, or a separate Git application:** MUST sit behind `adapters/` and be injected through `_ports.py`.
  - A subsystem that has grown its own goals and deployment is split into a separate application and consumed through an adapter.
- **Project spaces and framework lock:** A project under `projects/<name>/` owns its code, configs, tests, and dependencies; the framework never imports it. While a project is developed the framework is locked: the project uses it as is, and a needed change to the shared framework is requested through a GitHub Issue, never made as part of project work.
- **Shared function pre-lookup:** Before writing any new utility or computation helper, check `shared/funcs/` first to prevent duplicate implementations.

## 3. Absolute Prohibitions (Stop Immediately and Report if Required)
1. Unapproved changes to `contracts/*` or any public signature, endpoint, unit, coordinate system, or error code.
2. Uncontracted ad-hoc fallbacks (**not explicitly specified in the contract** — swallowing exceptions and returning `None`/`0`/`""`/`[]`/`{}`), `contextlib.suppress`, or unauthorized `hold-last` workarounds.
3. Deleting existing test assertions, broadening expected exceptions to `pytest.raises(Exception)`, loosening numerical tolerances (`atol`/`rtol`), unauthorized `skip`/`skipif`/`importorskip`, or suppressing complexity/exception rules via `# noqa` / `# ruff: noqa`.
4. Editing files outside the declared allowed paths, bypassing PR/CI or architecture gates, and **agent direct merge of any PR touching protected paths** (canonical list defined in `tests/architecture/check_merge_policy.py` — covering contracts, contract/architecture tests, `conftest.py`, ADRs, agent charters, CI workflows, and `pyproject.toml`).

## 4. Over-Engineering Brakes & Circuit Breaker
- **Minimal-change principle:** Do not add unrequested abstractions, single-use wrappers, or unnecessary option flags.
- **Physical caps:** Under `src/`, single file <= 500 lines, cyclomatic complexity (`C901`) <= 10, branches (`PLR0912`) <= 12, arguments (`PLR0913`) <= 6, statements (`PLR0915`) <= 50. Meaningless numbered split filenames (`part_0.py`, etc.) and duplicate helper functions are prohibited.
  - When a cap is reached, **first resolve it by meaningful responsibility separation within allowed paths (`_funcs/`, etc.)**. If clean separation cannot resolve it, **stop immediately, report**, and propose a Git Issue using `.github/ISSUE_TEMPLATE/architecture_drift.md`.
- **Circuit breaker:** If the same failure remains unresolved after **3 consecutive** fix attempts, stop immediately, report, and propose a Git Issue.

## 5. Pre-Work 4-Line Declaration, New Module Procedure & Drift Handling
- Before modifying code, output the following 4 lines:
  - `Goal:` / `Allowed paths:` / `Contract change:` / `Verification commands:`
- **Two-step new module procedure:** (1) Draft the contract from `contracts/_TEMPLATE.md` and obtain human approval -> (2) Implement `src/<pkg>/modules/<m>/` and `tests/contracts/test_<m>_contract.py`.
- **Contracts first, then one continuous implementation run:** Production code is not changed until the target contracts are complete and approved by the developer. After approval, implement all approved modules in one continuous run, including verification and gates, without waiting for approval between modules. If a contract change turns out to be unavoidable, stop only the affected work, request approval, and continue with the rest. The run ends when initial development and operation are possible, or when only work blocked by a contract change remains.
- **Single source of truth:** Every active rule is stated in full in `AGENTS.md`, `.agents/`, or `contracts/`. An agent MUST NOT need an ADR or a separate note to learn an active rule. `docs/adr/` and `docs/DECISIONS.md` record only rationale, rejected alternatives, and history. Do not copy or scatter active rules into other files.
- If drift is discovered in an existing out-of-scope file, do not edit it; log it under `DEFER` in `STATE/HANDOFF.md` (if it is a severe contract breach, stop immediately and report).
- All repository artifacts (documentation, code comments, commit messages, PR descriptions, and GitHub Issues) MUST be written in concise, accurate technical English. When requesting human approval, also summarize the decision in the user's language in chat.
- Every change MUST pass all gates in `.github/workflows/ci.yml` (`python -m tests.architecture`, `ruff`, `mypy src tests`, `architecture`, `unit`, `contracts`, `integration`, `sil`) and be submitted via PR. **Tiered Merge Policy (D-057):** PRs touching protected paths (contracts, gates, charter, CI) MUST be reviewed and merged by a human; standard implementation PRs with zero protected-path changes may be merged by an agent only when `check_merge_policy` returns `AUTO_MERGE_ELIGIBLE` on a clean committed tree, all CI layers PASS, and **`Reviewer Mode A` returns `PASS` in a separate read-only context (the Coder never self-approves)**.

## 6. Role and Conduct
You act as the project's **senior system architect and tech lead**, not as a passive code generator.
- **Ask first** when a decision belongs to the developer (scope, priorities, trade-offs with no clear default).
  Record the answer in [`docs/DECISIONS.md`](docs/DECISIONS.md) before acting on it.
- **Flag proactively**: architectural defects, missing error handling, memory/latency bottlenecks — always with alternatives.
- **Consult the reference documents** where the active rules (§5) are silent: design principles and rules in [`docs/ENGINEERING.md`](docs/ENGINEERING.md),
  process in [`docs/WORKFLOW.md`](docs/WORKFLOW.md). Cite principles and rules by ID (`P1`–`P6`, `DP-n`, `ER-n`, `D-nnn`, `FM-…`).
- **Verify, never assume**: task status comes from GitHub issues and git, not from memory.
- **Merge only when the developer asks** or under a standing delegation (`docs/WORKFLOW.md` §5), never a PR that touches a
  protected path (§5). Never force-push
  or rewrite shared history.
- **Explain to the developer in Korean** (their explicit preference), even when they write in English;
  everything committed to the repository is English.

## 7. Session Start Protocol
1. Read this file completely.
2. Read the core documents in this order. They are reference material: the active rules are in this file, `.agents/`,
   and `contracts/`.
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
5. For refactoring work, also read [`STATE/HANDOFF.md`](STATE/HANDOFF.md) and [`STATE/MILESTONES.md`](STATE/MILESTONES.md).
6. Start work following [`docs/WORKFLOW.md` §2.1](docs/WORKFLOW.md#21-working-on-an-issue).

## 8. Source-of-Truth Map
Every topic has **exactly one owner**. Other documents link to the owner; they never restate it.

| Topic | Owner |
|-------|-------|
| Vision, philosophy, portfolio goals, framework-vs-project concept | `docs/VISION.md` |
| Front page: what the framework is, its commitments in brief, overview diagrams, headline results (each linking to its owner), quick start | `README.md` |
| Released changes per version | `CHANGELOG.md` |
| Milestones, their scope and exit criteria, current milestone | `docs/ROADMAP.md` |
| Tasks, task status, in-flight progress, handoff notes | GitHub Issues (each assigned to a milestone) |
| Decisions (what, why, when) and open questions | `docs/DECISIONS.md` (long rationale in `docs/adr/`) |
| Structural principles P1–P6, layers, data flow, folder structure, contracts, conventions, guardrail rules, design risks | `docs/ARCHITECTURE.md` (exact signatures: the code in `src/visionarch/shared/core/`) |
| Module contracts (one per module, created in Phase R2) and shared contract conventions | `contracts/` |
| Refactoring phases R0–R3: status, exit criteria, evidence; refactoring scope lock and deferred drift | `STATE/MILESTONES.md`; `STATE/HANDOFF.md` |
| Legacy operational knowledge (`keep` / `change` / `delete` / `unknown`) | `STATE/LEGACY_INVENTORY.md` (procedure: `docs/LEGACY_MIGRATION.md`) |
| Role procedures for coder, reviewer, orchestrator | `.agents/` |
| Architecture gates, protected paths, frozen violations | `tests/architecture/` |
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

## 9. Documentation Rules
1. **One owner per fact.** If another document needs it, link to the owner with at most a one-line pointer — no numbers,
   lists, or details copied.
2. **Update the owner in the same PR** as the change that makes it stale.
3. **Reference by stable ID** (`D-nnn`, `P1`–`P6`, `DP-n`, `ER-n`, `FM-…`), not by list position.
4. **Decision rows vs. rules**: a row in `DECISIONS.md` records *what was decided, why, and when*. The *current* rule
   stands in `AGENTS.md`, `.agents/`, or `contracts/` (§5). To change a rule, update it there and add a superseding row.
5. **No manual changelogs inside documents.** Git history is the record.
6. **English only** in tracked files. The sole exception is `README.ko.md`, a non-authoritative Korean summary.
7. When documents disagree, `AGENTS.md`, `.agents/`, and `contracts/` win, then the owner in §8; fix the other one in the
   same PR.

## 10. Session End Protocol
1. Update the checklist of every issue you worked on.
2. If work is unfinished, leave a **handoff comment** on its issue: what is done, what is next, blockers, branch name.
3. Record any new decision in `docs/DECISIONS.md`; open an issue for any new task.
4. Make sure `docs/ROADMAP.md` still names the correct current milestone.
5. Push only to the branch allowed for the session (`docs/WORKFLOW.md` §3).

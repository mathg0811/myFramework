# Contracts Guide

- Maintain strictly one contract per module (`contracts/<module>.md`). Submodule contracts are prohibited.
- Always follow the **two-step procedure** when adding a new module: (1) draft the contract from `contracts/_TEMPLATE.md` and obtain human approval (discussion/Issue) -> (2) implement the module and its contract tests.
- Every contract MUST include a machine-readable `contract-spec` JSON block, verified by `tests/architecture/test_boundaries.py` against `src/<pkg>/modules/<module>/api.py` and `__init__.py` (exported symbols, parameter names/types, defaults, return types, dataclasses).
- Contracts sit above code as the highest source of truth. Any contract change MUST bump its SemVer (`MAJOR.MINOR.PATCH`), document breaking impact, and pass PR + CI gates plus human merge approval.
- **Controlled Simplification & Pruning:** Contract protection does NOT mean permanently fossilizing accumulated parameters, ad-hoc branches, or redundant stages. When a human approves a deletion/consolidation proposal from `Reviewer Mode B`, bump the contract `MAJOR` version and legitimately remove those parameters, code paths, and dedicated tests together. Conversely, when a special exception is approved to remain, document its rationale in `docs/adr/`.
- Reference `contracts/_shared.md` for shared numeric, unit, and error conventions instead of duplicating them in individual contracts.

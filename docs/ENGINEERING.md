# Engineering Rules

Mandatory rules for all code in this repository. Process rules (branches, PRs) are in [`WORKFLOW.md`](WORKFLOW.md);
architecture is in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## 1. Rules
1. **Docs first**: interface definition → document (`ARCHITECTURE.md` or an ADR) → contract tests → implementation.
2. **Fixed dependency direction**: `core` ← `runtime` / `tasks` / `io` / `guardrails` ← `pipeline` ← `apps`.
   `visionarch.core` imports no third-party package other than numpy (no onnxruntime, tensorrt, cv2, torch, ...).
   Enforced in CI: import-linter checks the layer order (`pyproject.toml`), and
   `tests/architecture/test_core_dependencies.py` checks the `core` allowlist (stdlib + numpy).
3. **Contract tests are mandatory**: every Protocol has a shared suite in `tests/contract/` that all implementations must pass.
4. **CI runs without a GPU**: the whole pipeline is validated with a deterministic `FakeBackend`. GPU tests are marked `@pytest.mark.gpu`.
5. **Coordinate convention**: every public bbox / keypoint is in *absolute pixels of the original frame*; bboxes are xyxy float32.
   Undoing letterbox or crop transforms is the post-processor's responsibility.
6. **Never trust model output**: every result passes the guardrail chain before reaching sinks or business logic.
7. **Windows compatibility**: assume `multiprocessing` spawn, use `pathlib`, make CUDA DLL search paths explicit,
   prefer Python tooling over shell scripts.
8. **Incremental delivery**: skeleton → contracts → fake implementation → real implementation.
9. **No silent fallback**: if a requested device, precision, or backend is not what actually runs, raise — never degrade quietly.
10. **Training is isolated** (principle P6): inference code never imports training code or training-only dependencies.
11. **Language**: English only in code, comments, and docs (D-012).

## 2. Code Style
Configured in `pyproject.toml`; CI fails on any violation.
- Formatting and linting: ruff (line length 100; rule sets incl. bugbear, pyupgrade, naming, docstrings, pathlib)
- Type checking: mypy **strict for the whole package and tests** (D-025); relax per module only with a recorded reason
- Tests: pytest; markers `gpu` (excluded by default) and `slow`; `--strict-markers`
- Coverage gates (branch coverage, D-026): whole package ≥ 80 %, `visionarch.core` ≥ 90 %; every feature PR ships its tests
- Docstrings: Google style on all public APIs
- Errors: raise from the `VisionArchError` hierarchy (`ARCHITECTURE.md` §5.10); never raise bare `Exception`

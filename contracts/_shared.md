# Shared Contract Conventions

All `contracts/<module>.md` files follow the shared conventions below. Do not duplicate them into individual module contracts.

## 1. Numeric, Unit & Semantic Conventions (Preventing Implicit Cross-Module Mismatches)
- **Time:** MUST use explicit suffixes — `float` seconds (`_s`) or `int` milliseconds (`_ms`). Whenever clock semantics matter, **distinguish wall-clock time (`_utc_ms`) from monotonic time (`_mono_ms`)**.
- **Angles:** Radians (`_rad`) by default; degrees MUST carry an explicit `_deg` suffix.
- **Length / Coordinate Systems:** MUST specify meters (`_m`) or normalized/pixels (`_px`). Domains with multiple coordinate frames MUST specify the **reference frame (`frame_id`, e.g., camera vs. world)** in the contract.
- **Image / Tensor Layouts:** Contracts MUST specify channel order (`RGB` vs. `BGR`), axis order (`HWC` vs. `CHW`), indexing convention (`0-based` vs. `1-based`), and `dtype`.
- **NaN / Inf:** Every floating-point input MUST raise `InvalidInputError` on `NaN` or `Inf` unless explicitly permitted by the contract.
- **Shared Cross-Module Boundary DTOs:** Core boundary data structures passed between two or more modules MUST be defined once in `src/<pkg>/shared/types.py` rather than duplicated per module, preventing parameter and type drift.

## 2. Standard Error Hierarchy (`src/<pkg>/shared/errors.py`)
| Error Type | Meaning | Retryable |
| :--- | :--- | :--- |
| `InvalidInputError` | Input schema, unit, range, overflow, or `NaN`/`Inf` violation | No |
| `DependencyTimeoutError` | Adapter or external I/O exceeded timeout budget | Yes |
| `DependencyFailureError` | Transient adapter or external I/O failure | Yes |
| `ContractViolationError` | Internal invariant or adapter output contract breach | No |

## 3. Persistent Data & Config Schema Evolution
- Config (YAML/JSON), result, cache, and checkpoint files persisted to disk or exchanged externally MUST declare a top-level **`schema_version`** field.
- When a format evolves, provide either an **explicit migration path** for older versions or a **clear version-mismatch `InvalidInputError`** (silently overwriting with defaults is prohibited).

## 4. Shared Non-Functional Rules
- Modules MUST NOT read `os.environ` / `os.getenv` directly; they receive an immutable `Config` object assembled in `apps/`.
- On exception or timeout, release any allocated resources/handles and propagate standard errors upstream.

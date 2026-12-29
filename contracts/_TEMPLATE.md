# Contract: <module_name>

> When adding a new module, copy this file to `contracts/<module_name>.md` and fill in every section.
> This document is the **highest source of truth** for the module; the `contract-spec` block below is mechanically verified against `api.py` and `__init__.py` by `tests/architecture/test_boundaries.py`.

- **Path:** `src/<pkg>/modules/<module_name>/` (public entry point: `api.py`)
- **Version:** `v1.0.0` (shared conventions: `contracts/_shared.md`)
- **Contract Tests:** `tests/contracts/test_<module_name>_contract.py`
- **Owner / Approver:** `@<owner>`

## 0. Machine-Verified Specification (`contract-spec`)
```json
{
  "module": "<module_name>",
  "version": "1.0.0",
  "exports": ["<InputType>", "<OutputType>", "<entry_fn>"],
  "dataclasses": {
    "<InputType>": ["values"],
    "<OutputType>": ["result"]
  },
  "functions": {
    "<entry_fn>": {
      "params": ["payload", "timeout_ms"],
      "param_types": {
        "payload": "<InputType>",
        "timeout_ms": "Milliseconds"
      },
      "defaults": {"timeout_ms": "1000"},
      "returns": "<OutputType>"
    }
  },
  "errors": ["InvalidInputError"]
}
```

## 1. Scope Boundary (In Scope / Out of Scope)
- **In Scope:** (Core transformations, computations, and validations owned by this module)
- **Out of Scope:** (Everything strictly excluded from this module — external I/O, retry policies, global state, UI/CLI formatting, etc.)

## 2. Dependency Rules
- **Allowed:** Standard library (excluding external I/O modules), `shared/`, injected `_ports.py` Protocols
- **Prohibited:** Direct imports of `apps/*` or `adapters/*`, another module's internals (`_*`), circular dependencies, direct `os.environ`/`os.getenv` reads, direct external I/O calls

## 3. Public Interface / Endpoints (`api.py`, `__init__.py`)
| Symbol | Kind | Signature / Fields | Input Constraints (Units, Ranges, NaN) | Output Guarantees |
| :--- | :--- | :--- | :--- | :--- |
| `<InputType>` | Dataclass | `...` | ... | Immutable (`frozen=True`) |
| `<OutputType>` | Dataclass | `...` | ... | Immutable (`frozen=True`) |
| `<entry_fn>` | Function | `<entry_fn>(...) -> <OutputType>` | `timeout_ms > 0`, no `NaN`/`Inf`, etc. | Finite `float`, non-null, etc. |

## 4. Error Semantics
| Error Type | Trigger Condition | Retryable |
| :--- | :--- | :--- |
| `InvalidInputError` | Input schema, unit, range, overflow, or `NaN`/`Inf` violation | No |
| `DependencyTimeoutError` | Injected adapter call exceeds `timeout_ms` (mark N/A if no adapter) | Yes |
| `DependencyFailureError` | Transient adapter or external runtime failure (mark N/A if no adapter) | Yes |
| `ContractViolationError` | Adapter output or internal invariant breach | No |

## 5. Invariants
- Cross-call mutable state: (default: stateless; if stateful, explicitly specify state-transition rules)
- On exception or timeout, no partial state may remain and allocated resources MUST be released.

## 6. Mandatory Test Vectors (`tests/contracts/test_<module_name>_contract.py`)
1. **Golden Valid Inputs:** Representative inputs and expected outputs (explicitly state `atol`/`rtol` tolerances).
2. **Boundary & Negative Inputs:** Empty inputs, non-positive timeouts, invalid types/overflow, `NaN`/`Inf` -> `InvalidInputError`.
3. **Fault Injection:** Adapter timeout -> `DependencyTimeoutError`, uncontracted adapter failure -> `DependencyFailureError`, corrupted output -> `ContractViolationError` *(pure computation modules with no adapter may declare "N/A — reason")*.
4. **Invariants & Adapter Compliance:** Statelessness verification + cross-verification with real adapter implementations (`src/<pkg>/adapters/`).

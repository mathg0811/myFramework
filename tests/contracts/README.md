# Module Contract Tests Guide (`tests/contracts/`)

[Tier 2: Modules] Maps 1:1 to `contracts/<module>.md` and verifies that each module's public entry point (`src/<pkg>/modules/<m>/api.py`) strictly obeys its promised contract.

## Mandatory 4 Test Categories (Required in Every `test_<module>_contract.py`)
1. **Golden Valid Inputs (Golden Vectors):** Verify output schema, units, and pinned numerical tolerances (`atol`/`rtol`) for representative inputs.
2. **Boundary & Negative Inputs:** Empty inputs, out-of-range values, `NaN`/`Inf`, and invalid types -> `InvalidInputError`.
3. **Fault Injection:** Timeout adapter -> `DependencyTimeoutError`, uncontracted failure -> `DependencyFailureError`, corrupted output -> `ContractViolationError` *(pure computation modules with no adapter may declare "N/A — reason" in their contract)*.
4. **Invariants & Adapter Compliance:**
   - Verify cross-call independence (statelessness invariant).
   - Cross-verify not only against fakes/mocks, but also against **real adapter implementations (`src/<pkg>/adapters/`)**.

## Prohibitions & Quality Standards
- Every test MUST carry `@pytest.mark.contract`.
- Deleting existing assertions, loosening `atol`/`rtol`, broadening exception types, or adding unauthorized `skip`s is strictly prohibited.
- **No tautological tests:** Never copy implementation logic to compute expected outputs; verify against independent input-output expectations and invariants defined in the contract.
- **Execution time budget:** Isolate adapters with fast fakes/in-memory implementations so contract tests remain fast (monitor latency regressions via `pytest --durations=5`).

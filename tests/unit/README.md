# Unit Tests Guide (`tests/unit/`)

[Tier 3: Functions] Fast, isolated verification of pure functions (`src/<pkg>/shared/funcs/` and `src/<pkg>/modules/<m>/_funcs/`).

## Mandatory Checklist for Coder Agents
1. Attach `@pytest.mark.unit` to every test.
2. **No external I/O, network, filesystem, or real adapter dependencies** (individual tests should run in milliseconds and the full `unit` suite in a few seconds — if slow tests show up in `pytest --durations=5`, suspect leaked I/O or heavy fixtures).
3. Required coverage categories:
   - Representative valid inputs (happy path)
   - Boundary values (`0`, negative values, empty inputs, min/max edges)
   - Invalid types and values (`bool`, `NaN`, `Inf`, `None`) -> verify explicit exception raising
4. Whenever modifying a shared function (`src/<pkg>/shared/funcs/`), run both these unit tests and the contract tests of all affected modules.

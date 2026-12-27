# Integration Tests Guide (`tests/integration/`)

Verifies **cross-module data flows** between two or more real modules, or **module + real adapter assembly (`src/<pkg>/apps/<app>/flow.py`)** boundaries.

## Mandatory Checklist for Coder Agents
1. Attach `@pytest.mark.integration` to every test.
2. **NEVER replace the boundary under test (Module A -> Module B or Module -> Adapter) with a mock.**
3. Required coverage categories:
   - Upstream module output schemas connect cleanly to downstream module input contracts without data loss.
   - Standard errors raised upstream or by adapters (`InvalidInputError`, `DependencyTimeoutError`, etc.) propagate accurately without being swallowed.
   - Repeated invocations do not leak state or cause unintended shared-data aliasing.

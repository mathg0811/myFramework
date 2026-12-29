# Contract trial

Draft contracts of the target architecture ([ADR-0003](../../docs/adr/0003-target-architecture.md)), with a thin
implementation on fakes that shows whether they fit together. **Not production code**: no model, camera, or library is
connected, and nothing here is imported by the framework.

- `contracts/`: the drafts to approve. They are kept here because the gate for `contracts/` at the root requires the
  implementation to exist. On approval they move there, and this directory is removed.
- `src/`, `tests/`: the trial.

```bash
python -m projects.contract_trial.check_contracts
```
```bash
python -m pytest -c projects/contract_trial/pyproject.toml --rootdir projects/contract_trial projects/contract_trial/tests
```

These checks are run by hand; CI does not include them.

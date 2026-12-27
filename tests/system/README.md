# System / App Tests Guide (`tests/system/`)

[Tier 1: Apps] Verifies that the fully assembled application meets system requirements and non-functional criteria (latency budgets, scenario KPIs).

## Two Execution Tiers (SIL vs. HIL)
1. **`tests/system/sil/` (Software-in-the-Loop — `@pytest.mark.sil`)**
   - Executes the assembled application entry point (`src/<pkg>/apps/<app>/main.py`) in a virtual/simulated environment.
   - **Included in PR/CI pipelines** and run automatically on every change.
   - Required elements: deterministic scenario specification (inputs/seed), target KPI + tolerances, and latency budget.
2. **`tests/system/hil/` (Hardware-in-the-Loop — `@pytest.mark.hil`)**
   - Connects to physical equipment, sensors, actuators, or a hardware bench to verify real timing, signals, and latency.
   - Excluded from standard PR CI; runs only on dedicated bench runners (`workflow_dispatch` / release gates).
   - Required elements: pre-flight hardware connection checks, safe timeout/emergency-stop teardown, and measured KPI pass criteria.

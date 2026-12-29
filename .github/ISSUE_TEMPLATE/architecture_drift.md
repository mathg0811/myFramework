---
name: Architecture Drift / Brake Triggered
about: Report a circuit breaker trip, 500-line/complexity cap breach, contract change approval request, or out-of-scope drift
title: "[DRIFT/BRAKE] <module_name or short summary>"
labels: ["architecture", "needs-triage"]
---

## 1. Trigger Type (Check Applicable)
- [ ] **Circuit Breaker Tripped** (same failure unresolved after 3 consecutive attempts)
- [ ] **Physical Cap Reached** (500-line file / cyclomatic complexity / branch or argument cap exceeded)
- [ ] **Contract Change Approval Request** (signature, endpoint, error, unit change, or redundant parameter removal)
- [ ] **Out-of-Scope Drift (`DEFER`)** (cross-module/shared-function contamination or duplicate helper discovered)
- [ ] **Runaway Recovery / Legacy Refactoring Audit Result** (Reviewer Mode B)

## 2. Location & Evidence
- **Target file / module:** `path/to/file.py:line`
- **Related contract:** `contracts/<module>.md`
- **Failed gate / raw command output:**
```text
(Paste raw failure logs or architecture gate output verbatim here)
```

## 3. Root-Cause Analysis (Facts Only — No Speculation)
- What is the issue:
- Why it could not be resolved cleanly within allowed paths:

## 4. Proposed Actions & Blast Radius
- **Contract Breaking?:** No / Yes (`MAJOR` / `MINOR` / `PATCH`)
- **Affected modules / call sites:**
  - `src/...`
- **Recommended options (1–2):**
  1. (Option A — Recommended)
  2. (Option B — Alternative)

## 5. Decision (to be completed by a human only)
- [ ] Approved (assign to next slice)
- [ ] Rejected / Deferred (record rationale)

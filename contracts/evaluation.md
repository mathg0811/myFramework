# Contract: evaluation

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/evaluation/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_evaluation_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** measure models and decide whether a candidate may replace the current one.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "evaluation",
  "version": "1.0.0",
  "exports": [
    "BenchmarkPlan",
    "Limit",
    "MetricPort",
    "benchmark",
    "evaluate",
    "gate",
    "pair_cases"
  ],
  "dataclasses": {
    "BenchmarkPlan": [
      "warmup",
      "repeats"
    ],
    "Limit": [
      "metric",
      "higher_is_better",
      "bound",
      "max_regression"
    ]
  },
  "functions": {
    "pair_cases": {
      "params": [
        "predictions",
        "labels"
      ],
      "param_types": {
        "predictions": "tuple[Prediction, ...]",
        "labels": "tuple[Label, ...]"
      },
      "defaults": {},
      "returns": "tuple[Case, ...]"
    },
    "evaluate": {
      "params": [
        "subject",
        "dataset",
        "cases",
        "metrics",
        "run"
      ],
      "param_types": {
        "subject": "str",
        "dataset": "str",
        "cases": "tuple[Case, ...]",
        "metrics": "tuple[MetricPort, ...]",
        "run": "RunRecord"
      },
      "defaults": {},
      "returns": "EvaluationReport"
    },
    "benchmark": {
      "params": [
        "subject",
        "call",
        "plan",
        "clock_ns",
        "run"
      ],
      "param_types": {
        "subject": "str",
        "call": "Callable[[], object]",
        "plan": "BenchmarkPlan",
        "clock_ns": "Callable[[], int]",
        "run": "RunRecord"
      },
      "defaults": {},
      "returns": "EvaluationReport"
    },
    "gate": {
      "params": [
        "candidate",
        "baseline",
        "limits"
      ],
      "param_types": {
        "candidate": "EvaluationReport",
        "baseline": "EvaluationReport | None",
        "limits": "tuple[Limit, ...]"
      },
      "defaults": {},
      "returns": "tuple[Verdict, ...]"
    }
  },
  "errors": [
    "InvalidInputError",
    "DependencyTimeoutError",
    "DependencyFailureError",
    "DependencyUnavailableError"
  ],
  "ports": {
    "MetricPort": {
      "compute": "(self, cases: tuple[Case, ...]) -> dict[str, float]"
    }
  }
}
```

## 1. Scope
- **In:** pairing predictions with labels, accuracy, latency, regression gates.
- **Out:** running the model, plots and dashboards, training-time validation curves.

## 2. Dependencies
`numpy` and `shared/`. `MetricPort` candidates: pycocotools or faster-coco-eval, TorchMetrics, TrackEval.

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `pair_cases` | One case per labelled step, `None` where no prediction exists. `Prediction.source_id` is the `sample_id` |
| `evaluate` | The values of all metrics plus `coverage`, the share of labelled steps with a prediction |
| `benchmark` | Median and 99th percentile of the measured calls; warm-up calls are left out |
| `gate` | One verdict per limit, against a fixed bound or a baseline |

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | No cases, no repeats, reports of different datasets |
| `Dependency*Error` | Raised by a metric; passed through |

## 5. Invariants and limits
- A missed prediction is never dropped from the count.
- A metric that was not measured, or has no baseline, is rejected, never assumed to be fine.
- Limit: latency numbers hold only for the environment in the `RunRecord`.

## 6. Mandatory test vectors
- missed steps lower the coverage
- benchmark leaves out the warm up
- gate rejects regression and what was not measured

# Contract: execution

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/execution/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_execution_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** run the steps in order: predict, check, reason, act; for files, live streams, and closed loops alike.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "execution",
  "version": "1.0.0",
  "exports": [
    "ActuatorPort",
    "Loop",
    "MetricsPort",
    "Pipeline",
    "PredictPort",
    "RunPlan",
    "RunSummary",
    "SinkPort",
    "SourcePort",
    "advance_step",
    "run",
    "start"
  ],
  "dataclasses": {
    "RunPlan": [
      "fallback",
      "history",
      "timeout_s",
      "deadline_s"
    ],
    "Pipeline": [
      "heads",
      "predict",
      "metrics",
      "spare",
      "rules",
      "analyzers",
      "policy",
      "space",
      "actuator"
    ],
    "Loop": [
      "memory",
      "history",
      "good",
      "on_spare",
      "last_seq"
    ],
    "RunSummary": [
      "steps",
      "new",
      "held",
      "missing",
      "events"
    ]
  },
  "functions": {
    "start": {
      "params": [
        "source_id",
        "pipeline",
        "plan"
      ],
      "param_types": {
        "source_id": "str",
        "pipeline": "Pipeline",
        "plan": "RunPlan"
      },
      "defaults": {},
      "returns": "Loop"
    },
    "advance_step": {
      "params": [
        "pipeline",
        "plan",
        "loop",
        "observation"
      ],
      "param_types": {
        "pipeline": "Pipeline",
        "plan": "RunPlan",
        "loop": "Loop",
        "observation": "Observation"
      },
      "defaults": {},
      "returns": "tuple[Loop, StepRecord]"
    },
    "run": {
      "params": [
        "source",
        "pipeline",
        "plan",
        "sink",
        "should_stop"
      ],
      "param_types": {
        "source": "SourcePort",
        "pipeline": "Pipeline",
        "plan": "RunPlan",
        "sink": "SinkPort",
        "should_stop": "Callable[[], bool]"
      },
      "defaults": {
        "should_stop": "lambda: False"
      },
      "returns": "RunSummary"
    }
  },
  "errors": [
    "InvalidInputError",
    "DependencyTimeoutError",
    "DependencyFailureError",
    "DependencyUnavailableError",
    "ContractViolationError"
  ],
  "ports": {
    "SourcePort": {
      "source_id": "(self) -> str",
      "read": "(self) -> Observation | None",
      "close": "(self) -> None"
    },
    "PredictPort": {
      "__call__": "(self, observation: Observation, timeout_s: float | None, /) -> Prediction"
    },
    "ActuatorPort": {
      "position": "(self) -> Array",
      "now": "(self) -> Timestamp",
      "apply": "(self, action: ShieldedAction) -> None",
      "halt": "(self) -> None"
    },
    "SinkPort": {
      "write": "(self, record: StepRecord) -> None",
      "close": "(self, events: tuple[Event, ...]) -> None"
    },
    "MetricsPort": {
      "count": "(self, name: str, labels: Mapping[str, str]) -> None",
      "time": "(self, name: str, seconds: float) -> None"
    }
  }
}
```

## 1. Scope
- **In:** the loop, retries and fallback, held results, actuator commands, timing, release of resources.
- **Out:** choosing reactions (`safety`), reading config (`apps`), an HTTP server (`apps`), dropping late frames (source adapter).

## 2. Dependencies
`shared/`, and the public functions of `safety` and `reasoning`. `inference` is not imported: `PredictPort` accepts a single model, a cascade, or an ensemble. Candidates behind the ports: OpenCV, PyAV, ROS 2, MuJoCo, Gymnasium, Rerun, OpenTelemetry.

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `start` | Checks that the parts fit before any data flows |
| `advance_step` | One observation in, one `StepRecord` out. For callers that own the loop, such as a server or a ROS node |
| `run` | Reads until the source ends or `should_stop`. Same step as above |

**Fallback.** `retry` repeats the call. `switch` uses the spare for this step, and for good if the main model is
unavailable. `hold` reuses the last prediction that no rule rejected, with its original time and status `held`. `miss`
gives a step without prediction.

**Closed loop.** Policy, action space, and actuator are given together or not at all. Every proposal passes the shield. Without a
safe command the actuator is halted.

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | Parts that do not fit; `seq` that does not increase |
| Others | Passed through when the reaction is `stop`, or when raised by a rule, an analyzer, a source, or a sink |

## 5. Invariants and limits
- However a run ends, the actuator is halted first, then the source and the sink are closed. One failure does not prevent the rest.
- Every step gives exactly one record, also a missing one. Every fallback leaves a verdict and a count.
- A missed `deadline_s` is counted; the result is still delivered. Stale actions are stopped by `valid_s`.
- Limit: steps run one after another. Overlapping steps for higher throughput would change the internals, not this contract.
- Limit: Python is not hard real time. Control below about 10 ms belongs in the device or a ROS 2 controller.

## 6. Mandatory test vectors
- retry hold and expiry
- first step without a good result is missing not flagged as good
- switch is for one step after a timeout and for good when unavailable
- bug stops the run but everything is closed
- nan output is not retried
- wiring and order are checked
- should stop ends a live source

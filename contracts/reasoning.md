# Contract: reasoning

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/reasoning/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_reasoning_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** follow the world over time: tracks, derived values, events, forecasts, and proposals.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "reasoning",
  "version": "1.0.0",
  "exports": [
    "AnalyzerPort",
    "Memory",
    "PolicyPort",
    "WorldModelPort",
    "advance",
    "finish",
    "forecast",
    "start"
  ],
  "dataclasses": {
    "Memory": [
      "source_id",
      "state",
      "parts"
    ]
  },
  "functions": {
    "start": {
      "params": [
        "source_id",
        "heads",
        "analyzers"
      ],
      "param_types": {
        "source_id": "str",
        "heads": "tuple[str, ...]",
        "analyzers": "tuple[AnalyzerPort, ...]"
      },
      "defaults": {},
      "returns": "Memory"
    },
    "advance": {
      "params": [
        "memory",
        "step",
        "analyzers",
        "policy"
      ],
      "param_types": {
        "memory": "Memory",
        "step": "Step",
        "analyzers": "tuple[AnalyzerPort, ...]",
        "policy": "PolicyPort | None"
      },
      "defaults": {
        "policy": "None"
      },
      "returns": "tuple[Memory, Decision]"
    },
    "finish": {
      "params": [
        "memory",
        "analyzers"
      ],
      "param_types": {
        "memory": "Memory",
        "analyzers": "tuple[AnalyzerPort, ...]"
      },
      "defaults": {},
      "returns": "tuple[Event, ...]"
    },
    "forecast": {
      "params": [
        "state",
        "action",
        "horizon_s",
        "world"
      ],
      "param_types": {
        "state": "State",
        "action": "Action | None",
        "horizon_s": "float",
        "world": "WorldModelPort"
      },
      "defaults": {},
      "returns": "State"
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
    "AnalyzerPort": {
      "analyzer_id": "(self) -> str",
      "needs": "(self) -> tuple[str, ...]",
      "gives": "(self) -> tuple[str, ...]",
      "start": "(self) -> object",
      "update": "(self, step: Step, values: Mapping[str, Head], memory: object) -> tuple[object, Mapping[str, Head], tuple[Event, ...]]",
      "finish": "(self, memory: object) -> tuple[Event, ...]"
    },
    "PolicyPort": {
      "propose": "(self, state: State, step: Step) -> Action | None"
    },
    "WorldModelPort": {
      "predict": "(self, state: State, action: Action | None, horizon_s: float) -> State"
    }
  }
}
```

## 1. Scope
- **In:** chaining analyzers, memory per source, calling a policy or a world model.
- **Out:** running neural networks (`inference`), limiting actions (`safety`), project-specific measurements (project).

## 2. Dependencies
`numpy`, `scipy`, and `shared/`. Trackers from Supervision or Roboflow fit behind `AnalyzerPort`. A policy or world model that is a neural network is put together by the app: it wraps `inference.predict` in a small object that fits the port, because an adapter may not import a module.

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `start` | Checks that every analyzer finds what it `needs` among the heads and earlier `gives` |
| `advance` | Digests one step and returns new memory. Only a `new` step changes memory. A `held` step may still lead to a proposal; a `missing` one never does |
| `finish` | Events that were still open at the end of the stream |
| `forecast` | The state after `horizon_s`, by a world model. Repeated calls add up |

An analyzer whose input was rejected is skipped for that step: it sees a gap in time, not an invented value.

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | Missing or doubly defined values at `start`; a step of another source; `horizon_s <= 0` |
| `ContractViolationError` | An analyzer gives other values than it declares; a forecast with the wrong time |
| `Dependency*Error` | From a policy or world model; passed through |

## 5. Invariants and limits
- Memory is a value that is handed in and out. The module keeps nothing, so two sources never mix.
- Speeds use timestamps, never the number of steps.
- Limit: analyzers run in the given order, not in parallel.

## 6. Mandatory test vectors
- only new steps change memory
- rejected head is a gap not a crash
- wiring errors show up at start
- forecast is marked with its horizon

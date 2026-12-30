# Contract: safety

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/safety/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_safety_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** judge results, choose the reaction to errors, and limit actions before they reach a device.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "safety",
  "version": "1.0.0",
  "exports": [
    "Checked",
    "FallbackPlan",
    "RulePort",
    "check",
    "check_plan",
    "react",
    "shield"
  ],
  "dataclasses": {
    "Checked": [
      "prediction",
      "verdicts"
    ],
    "FallbackPlan": [
      "max_attempts",
      "on_transient",
      "on_invalid_output",
      "on_unavailable",
      "hold_max_age_s"
    ]
  },
  "functions": {
    "check": {
      "params": [
        "prediction",
        "observation",
        "history",
        "rules"
      ],
      "param_types": {
        "prediction": "Prediction",
        "observation": "Observation",
        "history": "tuple[Step, ...]",
        "rules": "tuple[RulePort, ...]"
      },
      "defaults": {},
      "returns": "Checked"
    },
    "check_plan": {
      "params": [
        "plan",
        "has_spare"
      ],
      "param_types": {
        "plan": "FallbackPlan",
        "has_spare": "bool"
      },
      "defaults": {},
      "returns": "None"
    },
    "react": {
      "params": [
        "error",
        "attempt",
        "held_age_s",
        "plan"
      ],
      "param_types": {
        "error": "VisionArchError",
        "attempt": "int",
        "held_age_s": "float | None",
        "plan": "FallbackPlan"
      },
      "defaults": {},
      "returns": "Reaction"
    },
    "shield": {
      "params": [
        "action",
        "space",
        "current",
        "now"
      ],
      "param_types": {
        "action": "Action",
        "space": "ActionSpace",
        "current": "Array",
        "now": "Timestamp"
      },
      "defaults": {},
      "returns": "ShieldedAction"
    }
  },
  "errors": [
    "InvalidInputError"
  ],
  "ports": {
    "RulePort": {
      "rule_id": "(self) -> str",
      "apply": "(self, prediction: Prediction, observation: Observation, history: tuple[Step, ...]) -> Checked"
    }
  }
}
```

## 1. Scope
- **In:** rules on predictions, fallback policy, action shield.
- **Out:** carrying out reactions (`execution`), estimating uncertainty (`learning`, `inference`).

## 2. Dependencies
`numpy` and `shared/`. No adapter. Rules implement `RulePort`: general ones live here, project-specific ones in the project. An adapter holds no rules, because `Checked` is a type of this module.

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `check` | Applies rules in order. A rule may refine a prediction and says so. A rejected head is removed. Rules see only `new` steps as history |
| `check_plan` | Refuses a fallback plan that cannot work: `switch` without a spare, `hold` without an age limit |
| `react` | Chooses `retry`, `switch`, `hold`, `miss`, or `stop` for an error. A hold that is too old becomes `miss` |
| `shield` | Limits a proposal to its range, then to its rate, starting from the present position. Rejects an unknown space, NaN, and an expired or future proposal |

`FallbackPlan` has no defaults for reactions: whoever writes the config chooses them.

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | A fallback plan that cannot work; a present position of the wrong size; clocks that differ |

Contract errors and bad input always give `stop`; no setting can change that.

## 5. Invariants and limits
- Pure functions; no state and no clock of their own.
- No command leaves `shield` faster than the rate limit. If the present position is out of range, the command moves back at the allowed rate.
- Every change of a value has a `flag`, every removal a `reject`.
- Limit: the shield checks ranges and rates of single joints, not collisions. **It does not replace the safety functions of a robot controller.**

## 6. Mandatory test vectors
- rejected head is removed and held steps are not history
- reactions
- plan that cannot work is refused
- shield limits rate then rejects what it cannot trust

# Contract: optimization

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/optimization/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_optimization_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** make an exported model smaller or faster, and show that it still gives the same results.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "optimization",
  "version": "1.0.0",
  "exports": [
    "OptimizerPort",
    "check_parity",
    "optimize"
  ],
  "dataclasses": {},
  "functions": {
    "optimize": {
      "params": [
        "artifact",
        "plan",
        "optimizer",
        "calibration"
      ],
      "param_types": {
        "artifact": "ModelArtifact",
        "plan": "OptimizePlan",
        "optimizer": "OptimizerPort",
        "calibration": "tuple[Observation, ...]"
      },
      "defaults": {
        "calibration": "()"
      },
      "returns": "ModelArtifact"
    },
    "check_parity": {
      "params": [
        "pairs",
        "tolerances"
      ],
      "param_types": {
        "pairs": "tuple[tuple[Prediction, Prediction], ...]",
        "tolerances": "Mapping[str, float]"
      },
      "defaults": {},
      "returns": "tuple[Verdict, ...]"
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
    "OptimizerPort": {
      "optimize": "(self, artifact: ModelArtifact, plan: OptimizePlan, calibration: tuple[Observation, ...]) -> tuple[FileRef, ...]"
    }
  }
}
```

## 1. Scope
- **In:** precision change, quantization, runtime compilation, comparison of two versions.
- **Out:** export from PyTorch (`learning`), accuracy on a dataset (`evaluation`).

## 2. Dependencies
`numpy` and `shared/`. `OptimizerPort` candidates: ONNX Runtime tools, NVIDIA Model Optimizer, the TensorRT compiler.

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `optimize` | A new artifact with the same `ModelSpec` and a `RunRecord` that names its source |
| `check_parity` | One verdict per key of `tolerances`, which is `<head>.<array>`: the largest difference over all pairs against its tolerance |

**Boxes.** In heads of kind `boxes`, a box is compared with the box of the same class that overlaps it most (IoU at least
0.5, best overlap first, each box used once). The key `<head>.unmatched` is the largest share of boxes, over all pairs and
both sides, that may stay without a counterpart. Without this key, one unmatched box rejects every key of the head.
Boxes near the score threshold of the codec are the expected case; `evaluation` judges their effect on accuracy.

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | A `torch` artifact, `int8` without calibration data, no pairs, `unmatched` for a head of another kind |
| `ContractViolationError` | The optimizer returned no files |
| `Dependency*Error` | Raised by the optimizer; passed through |

## 5. Invariants and limits
- The source artifact is never changed.
- A missing head or array, another head kind, or different shapes are a `reject`, not an error.
- Limit: rows of all other kinds are compared by position.

## 6. Mandatory test vectors
- definition survives and lineage points back
- parity
- boxes are compared by overlap and unmatched boxes are limited

# Contract: inference

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/inference/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_inference_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** run finished models and return named heads, whatever the runtime.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "inference",
  "version": "1.0.0",
  "exports": [
    "CascadePlan",
    "CodecPort",
    "CombinerPort",
    "Predictor",
    "RuntimePort",
    "cascade",
    "combine",
    "predict"
  ],
  "dataclasses": {
    "Predictor": [
      "artifact",
      "codec",
      "runtime"
    ],
    "CascadePlan": [
      "region_head",
      "image_stream",
      "max_regions",
      "padding"
    ]
  },
  "functions": {
    "predict": {
      "params": [
        "predictor",
        "observations",
        "timeout_s"
      ],
      "param_types": {
        "predictor": "Predictor",
        "observations": "tuple[Observation, ...]",
        "timeout_s": "float | None"
      },
      "defaults": {
        "timeout_s": "None"
      },
      "returns": "tuple[Prediction, ...]"
    },
    "cascade": {
      "params": [
        "first",
        "second",
        "plan",
        "observation",
        "timeout_s"
      ],
      "param_types": {
        "first": "Predictor",
        "second": "Predictor",
        "plan": "CascadePlan",
        "observation": "Observation",
        "timeout_s": "float | None"
      },
      "defaults": {
        "timeout_s": "None"
      },
      "returns": "Prediction"
    },
    "combine": {
      "params": [
        "predictions",
        "combiners"
      ],
      "param_types": {
        "predictions": "tuple[Prediction, ...]",
        "combiners": "Mapping[str, CombinerPort]"
      },
      "defaults": {},
      "returns": "Prediction"
    }
  },
  "errors": [
    "InvalidInputError",
    "DependencyTimeoutError",
    "DependencyFailureError",
    "DependencyUnavailableError",
    "InvalidOutputError",
    "ContractViolationError"
  ],
  "ports": {
    "RuntimePort": {
      "run": "(self, tensors: Mapping[str, Array], timeout_s: float | None) -> Mapping[str, Array]"
    },
    "CodecPort": {
      "encode": "(self, observations: tuple[Observation, ...]) -> tuple[Mapping[str, Array], object]",
      "decode": "(self, tensors: Mapping[str, Array], context: object) -> tuple[Mapping[str, Head], ...]"
    },
    "CombinerPort": {
      "combine": "(self, heads: tuple[Head, ...]) -> Head"
    }
  }
}
```

## 1. Scope
- **In:** one model, a two-stage cascade, combining several models, checking outputs against the model definition.
- **Out:** retries and fallback (`safety`, `execution`), loading files (runtime adapters), tracking.

## 2. Dependencies
`numpy` and `shared/`. `RuntimePort` candidates: ONNX Runtime, TensorRT, OpenVINO, native PyTorch for models that cannot be exported, a remote API. A `CodecPort` belongs to a model family, not to a runtime.

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `predict` | One runtime call per batch. Results follow the order of the observations and contain exactly the heads of `ModelSpec` |
| `cascade` | Runs the second model on the best `max_regions` regions as one batch, within one shared `timeout_s`. Rows of its heads follow the regions; pixels are those of the full image |
| `combine` | Merges predictions of the same observation. A head with several sources needs a `CombinerPort`; its disagreement becomes the uncertainty |

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | A required stream is missing or of another kind; predictions of different observations; no combiner for a shared head |
| `DependencyTimeoutError` | The runtime missed `timeout_s`, or the first model used the whole budget |
| `DependencyFailureError`, `DependencyUnavailableError` | From the runtime; passed through. A runtime never falls back silently, for example from GPU to CPU |
| `InvalidOutputError` | NaN or infinity in an output |
| `ContractViolationError` | Heads differ from `ModelSpec`, or a cascade returns more than one row per region |

## 5. Invariants and limits
- Stateless; a `Predictor` may be shared if its runtime allows it.
- Without regions the heads of the second model are absent. Absent means "not computed", an empty array means "nothing found".
- Limit: a cascade maps back `keypoints`, `keypoints_3d`, `classes`, and `vector` heads. Masks per region come later.
- Limit: `timeout_s` is only as strict as the runtime; a native call that cannot be interrupted returns late.

## 6. Mandatory test vectors
- multi head batch keeps order and identity
- faults
- cascade maps back to the image in one batch
- cascade without regions leaves the second head out
- ensemble reports disagreement

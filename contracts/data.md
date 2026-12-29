# Contract: data

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/data/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_data_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** turn recordings and labels into versioned datasets whose rights are known.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "data",
  "version": "1.0.0",
  "exports": [
    "DatasetPlan",
    "IngestItem",
    "LabelToolPort",
    "Purpose",
    "ReviewPlan",
    "StorePort",
    "build_version",
    "check_use",
    "collect_labels",
    "ingest",
    "request_labels",
    "select_for_review"
  ],
  "dataclasses": {
    "IngestItem": [
      "sample_id",
      "group_id",
      "uris",
      "license",
      "remote_allowed",
      "rights_note"
    ],
    "ReviewPlan": [
      "budget",
      "per_sample",
      "min_gap"
    ],
    "DatasetPlan": [
      "name",
      "version",
      "shares",
      "previous"
    ]
  },
  "functions": {
    "ingest": {
      "params": [
        "items",
        "store"
      ],
      "param_types": {
        "items": "tuple[IngestItem, ...]",
        "store": "StorePort"
      },
      "defaults": {},
      "returns": "tuple[Sample, ...]"
    },
    "select_for_review": {
      "params": [
        "candidates",
        "plan"
      ],
      "param_types": {
        "candidates": "tuple[ReviewItem, ...]",
        "plan": "ReviewPlan"
      },
      "defaults": {},
      "returns": "tuple[ReviewItem, ...]"
    },
    "request_labels": {
      "params": [
        "items",
        "tool"
      ],
      "param_types": {
        "items": "tuple[ReviewItem, ...]",
        "tool": "LabelToolPort"
      },
      "defaults": {},
      "returns": "str"
    },
    "collect_labels": {
      "params": [
        "ticket",
        "tool"
      ],
      "param_types": {
        "ticket": "str",
        "tool": "LabelToolPort"
      },
      "defaults": {},
      "returns": "tuple[Label, ...] | None"
    },
    "build_version": {
      "params": [
        "samples",
        "labels",
        "plan"
      ],
      "param_types": {
        "samples": "tuple[Sample, ...]",
        "labels": "tuple[Label, ...]",
        "plan": "DatasetPlan"
      },
      "defaults": {},
      "returns": "DatasetVersion"
    },
    "check_use": {
      "params": [
        "dataset",
        "purpose"
      ],
      "param_types": {
        "dataset": "DatasetVersion",
        "purpose": "Purpose"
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
    "StorePort": {
      "put": "(self, uri: str) -> FileRef"
    },
    "LabelToolPort": {
      "push": "(self, items: tuple[ReviewItem, ...]) -> str",
      "pull": "(self, ticket: str) -> tuple[Label, ...] | None"
    }
  }
}
```

## 1. Scope
- **In:** describing recordings, choosing what to label, exchanging labels with a labelling tool, group-wise splits, checks of data rights.
- **Out:** decoding media (source adapters), the labelling tool itself, storage (`StorePort`), training.

## 2. Dependencies
Standard library and `shared/`. Candidates behind the ports: CVAT, Label Studio (`LabelToolPort`); local disk, DVC, object storage (`StorePort`).

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `ingest` | One `Sample` per item, with content hashes. `sample_id` must be unique |
| `select_for_review` | Highest priority first; at most `budget` items, `per_sample` per sample, and `min_gap` steps apart |
| `request_labels`, `collect_labels` | Asynchronous: a ticket first, `None` until the task is finished |
| `build_version` | A group is never divided over splits. Groups of `previous` keep their split, so an evaluation set stays frozen. A human label replaces a model label |
| `check_use` | One `reject` per sample whose rights forbid the purpose; empty means allowed |

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | Duplicate `sample_id`, shares that do not sum to 1, a label of an unknown sample, nothing to label |
| `Dependency*Error` | Raised by a port; passed through |

## 5. Invariants and limits
- A `DatasetVersion` never changes; a correction is a new version.
- Splits depend only on `group_id`, the shares, and `previous`, not on the order of the samples.
- `remote_allowed` is `false` and the licence is `unknown` unless someone states otherwise.
- Limit: labels are held in memory. Very large mask datasets need labels by file reference, which is a later version.

## 6. Mandatory test vectors
- groups never cross splits and old groups keep theirs
- human label beats model label in any order
- rights default to the strictest
- selection respects budget spread and labels arrive later
- bad input

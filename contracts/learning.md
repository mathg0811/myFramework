# Contract: learning

> Provisional (D-064) until merged by the developer. Exact signatures: §0. Shared types, units, and errors: `_shared.md`.

- **Path:** `src/visionarch/modules/learning/` (public entry point: `api.py`)
- **Version:** `1.0.0`
- **Contract tests:** `tests/contracts/test_learning_contract.py`
- **Approver:** `@mathg0811`

**Purpose:** define models and train them, on this machine or on a remote one, from one job description.

## 0. Machine-verified specification (`contract-spec`)
```json
{
  "module": "learning",
  "version": "1.0.0",
  "exports": [
    "ArtifactStorePort",
    "RemoteTrainerPort",
    "SampleReaderPort",
    "TrackerPort",
    "TrainSpec",
    "TrainingJob",
    "check_job",
    "collect",
    "export",
    "submit",
    "train"
  ],
  "dataclasses": {
    "TrainSpec": [
      "dataset",
      "train_split",
      "val_split",
      "loss_weights",
      "epochs",
      "seed",
      "freeze",
      "params"
    ],
    "TrainingJob": [
      "model",
      "train",
      "code_version",
      "environment"
    ]
  },
  "functions": {
    "check_job": {
      "params": [
        "job"
      ],
      "param_types": {
        "job": "TrainingJob"
      },
      "defaults": {},
      "returns": "tuple[Verdict, ...]"
    },
    "train": {
      "params": [
        "job",
        "reader",
        "store",
        "tracker",
        "resume_from"
      ],
      "param_types": {
        "job": "TrainingJob",
        "reader": "SampleReaderPort",
        "store": "ArtifactStorePort",
        "tracker": "TrackerPort",
        "resume_from": "FileRef | None"
      },
      "defaults": {
        "resume_from": "None"
      },
      "returns": "ModelArtifact"
    },
    "submit": {
      "params": [
        "job",
        "remote"
      ],
      "param_types": {
        "job": "TrainingJob",
        "remote": "RemoteTrainerPort"
      },
      "defaults": {},
      "returns": "str"
    },
    "collect": {
      "params": [
        "ticket",
        "remote"
      ],
      "param_types": {
        "ticket": "str",
        "remote": "RemoteTrainerPort"
      },
      "defaults": {},
      "returns": "ModelArtifact | None"
    },
    "export": {
      "params": [
        "artifact",
        "target_format",
        "store"
      ],
      "param_types": {
        "artifact": "ModelArtifact",
        "target_format": "str",
        "store": "ArtifactStorePort"
      },
      "defaults": {},
      "returns": "ModelArtifact"
    }
  },
  "errors": [
    "InvalidInputError",
    "DependencyTimeoutError",
    "DependencyFailureError",
    "DependencyUnavailableError"
  ],
  "ports": {
    "SampleReaderPort": {
      "read": "(self, sample: Sample) -> Iterator[Observation]"
    },
    "ArtifactStorePort": {
      "save": "(self, name: str, content: bytes) -> FileRef",
      "load": "(self, file: FileRef) -> bytes"
    },
    "TrackerPort": {
      "log": "(self, step: int, values: Mapping[str, float]) -> None"
    },
    "RemoteTrainerPort": {
      "submit": "(self, document: str) -> str",
      "fetch": "(self, ticket: str) -> ModelArtifact | None"
    }
  }
}
```

## 1. Scope
- **In:** building a model from `ModelSpec`, training, resuming, submitting a remote job, exporting to an exchange format.
- **Out:** inference at run time, quantization, metrics of record (`evaluation`), downloading weights (adapter).

## 2. Dependencies
`shared/` and **PyTorch with its ecosystem** (Tier 3: the only owner among the modules; optional extra. Native PyTorch inference is a separate Tier 4 runtime adapter). No PyTorch type appears in this contract. Candidates: torchvision, timm, Transformers, Lightning or Accelerate inside; MLflow or W&B (`TrackerPort`); a cloud training service (`RemoteTrainerPort`).

## 3. Behaviour
| Function | Guarantee |
|----------|-----------|
| `check_job` | Every problem of a job at once, before a costly run: a loss without a head, a head with neither loss nor freeze entry, a freeze entry that names no part, nothing left to train, an empty split, the same split twice |
| `train` | A finished `ModelArtifact` of format `torch`. `resume_from` continues from a checkpoint |
| `submit`, `collect` | Sends the job as a JSON document; the remote side rebuilds the identical job. `None` until it is finished |
| `export` | A new artifact in another format with the same `ModelSpec`. Conversion needs PyTorch, therefore it belongs here |

The artifact carries the strictest licence of its samples and pretrained weights.

**Model and training are separate parts of one job.** `ModelSpec` travels with the artifact; `TrainSpec` stays behind.
`loss_weights` has one entry per trained head. An external backbone with own heads, a multi-head model, and a world model
differ only in `ModelSpec`. `params` belong to the selected implementation, which validates them.

## 4. Errors
| Error | When |
|-------|------|
| `InvalidInputError` | `check_job` found a problem; export of something other than a `torch` artifact; a sample may not leave this machine |
| `Dependency*Error` | Raised by a port, including a checkpoint whose hash does not match |

## 5. Invariants and limits
- Data without `remote_allowed` is never submitted; the check runs before the first network call.
- The version of an artifact is derived from the job. Same job, same version. Bit-identical weights are not promised on GPUs.
- `RunRecord` names the dataset version, code version, and environment of every artifact.
- Limit: export formats and their support depend on the model; the result is checked with `optimization.check_parity`.

## 6. Mandatory test vectors
- same job gives same artifact and export keeps the definition
- remote side rebuilds the identical job from the document
- data that may not leave is never submitted
- check job names every problem and corrupt checkpoint is reported
- artifact carries the strictest rights

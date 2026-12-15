# Training image (D-018, docs/ENVIRONMENT.md §3): the version-fragile training stack, pinned.
# The repository is mounted at /work and the data root at /data at run time; nothing is copied in,
# so tier-B data never enters an image layer (DATA_POLICY).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir "numpy>=1.26,<2.3" "pydantic>=2.8" "pyyaml>=6.0"

ENV PYTHONPATH=/work/src:/work/packages/visionarch-data/src:/work/packages/visionarch-train/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /work

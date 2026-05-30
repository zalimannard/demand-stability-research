# Reproducible container for the demand-stability research pipeline.
#
# Build:   docker build -t demand-stability .
# Run:     docker run --rm -v $(pwd)/outputs:/app/outputs demand-stability \
#              python scripts/run_pipeline.py --config configs/quick_synthetic.yaml
#
# This image pins CPython 3.14 — the interpreter requirements-lock.txt was
# resolved on — so the container reproduces exactly the environment the thesis
# results were generated with (rather than a different interpreter version).

FROM python:3.14-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-lock.txt requirements-lock.txt
COPY pyproject.toml pyproject.toml
COPY README.md README.md

RUN pip install --upgrade pip \
    && pip install -r requirements-lock.txt \
    && pip install -e .

COPY src/ src/
COPY tests/ tests/
COPY scripts/ scripts/
COPY configs/ configs/
COPY docs/ docs/

ENTRYPOINT ["python"]
CMD ["scripts/run_pipeline.py", "--config", "configs/quick_synthetic.yaml"]

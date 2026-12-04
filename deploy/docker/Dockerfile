# AxiomServe serving image (CPU, replay backend).
#
# Serves the deployed Phase 5 policy on recorded answers of held-out problems, with the measured T4 cost
# model, so the full production stack (API, scheduler, metrics, autoscaling) runs on a laptop.
# The GPU image (Dockerfile.gpu) runs the same server with `--backend vllm`.
#
# Build (from the repository root, after `uv run axiom export-demo`):
#   docker build -f deploy/docker/Dockerfile -t axiomserve:cpu .

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
# CPU-only PyTorch: the controller is a few-thousand-parameter MLP/GRU; no CUDA libraries needed.
ARG TORCH_SPEC=torch
RUN python -m venv /opt/venv && /opt/venv/bin/pip install \
        --index-url https://download.pytorch.org/whl/cpu "${TORCH_SPEC}"
COPY pyproject.toml README.md ./
COPY src ./src
RUN /opt/venv/bin/pip install ".[serve]"

FROM python:3.12-slim
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    AXIOM_BUNDLE=/app/bundle AXIOM_MAX_BATCH=32 AXIOM_BACKEND=replay
RUN useradd --create-home --uid 10001 axiom
COPY --from=build /opt/venv /opt/venv
COPY --chown=axiom:axiom proto /app/proto
COPY --chmod=755 deploy/docker/entrypoint.sh /app/entrypoint.sh
COPY --chown=axiom:axiom deploy/bundle /app/bundle
WORKDIR /app
USER axiom
EXPOSE 8000 50051
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/ready').status != 200)"
ENTRYPOINT ["/app/entrypoint.sh"]

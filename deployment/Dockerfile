# Multi-stage CPU serving image (ONNX Runtime; slim, cached layers, non-root runtime user)
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

# 1. Cache third-party dependency wheels separately from application source edits
COPY pyproject.toml README.md ./
RUN pip install --upgrade pip && \
    pip wheel --wheel-dir /wheels \
      "numpy>=1.26" \
      "pandas>=2.1" \
      "scipy>=1.11" \
      "scikit-learn>=1.4" \
      "pyyaml>=6.0" \
      "pydantic>=2.6" \
      "pyarrow>=15.0" \
      "fastapi>=0.110" \
      "uvicorn[standard]>=0.29" \
      "onnx>=1.16" \
      "onnxruntime>=1.18" \
      "onnxscript>=0.1"

# 2. Build project wheel cleanly without re-resolving third-party wheels
COPY src ./src
COPY deployment ./deployment
RUN pip wheel --no-deps --wheel-dir /wheels .

# --- Slim non-root runtime image ---
FROM python:3.12-slim AS runtime

ENV MODEL_BUNDLE_DIR=/app/artifacts/bundles/tcn_latest \
    UNCERTAINTY_WIDTH_THRESHOLD=3.0 \
    MAX_BATCH_SIZE=512 \
    LOG_LEVEL=INFO \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --gid 10001 appgroup && \
    useradd --uid 10001 --gid appgroup --create-home --shell /bin/bash appuser

WORKDIR /app

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels /wheels/*.whl && rm -rf /wheels

COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser deployment ./deployment
COPY --chown=appuser:appuser src ./src

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "deployment.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

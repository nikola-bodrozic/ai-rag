FROM python:3.10-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install --prefix=/install \
                --extra-index-url https://download.pytorch.org/whl/cpu \
                -r requirements.txt

FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.model_cache \
    SENTENCE_TRANSFORMERS_HOME=/app/.model_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DATA_DIR=/app/data

WORKDIR /app
COPY --from=builder /install /usr/local
COPY *.py ./

RUN useradd -m -u 10001 appuser && \
    mkdir -p /app/data /app/.model_cache && \
    chown -R appuser:appuser /app

USER appuser
CMD ["tail", "-f", "/dev/null"]
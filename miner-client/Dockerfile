# bitAI miner: CUDA-enabled PyTorch that falls back to CPU when no GPU is visible.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    BITAI_URL=wss://rpc.bitaichain.org \
    BITAI_ROLE=miner \
    BITAI_LOG_LEVEL=INFO

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin miner

WORKDIR /app

COPY requirements.txt /app/requirements.txt

# CUDA wheels run on NVIDIA GPUs and also execute on CPU-only hosts.
RUN pip install --upgrade pip \
    && pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128 \
    && pip install -r /app/requirements.txt

COPY miner.py docker-entrypoint.sh /app/
COPY bitai_miner /app/bitai_miner
RUN chmod +x /app/docker-entrypoint.sh \
    && mkdir -p /app/artifacts \
    && chown -R miner:miner /app

USER miner

VOLUME ["/app/artifacts"]

ENTRYPOINT ["/app/docker-entrypoint.sh"]

# ALM Chat — the app, the embedding model and Hebrew OCR in one image.
# The LLM is NOT inside: it runs as Ollama on the host or as an org endpoint (LLM_BASE_URL).
#
# Build for a regular (Intel/AMD) PC, also from an Apple-silicon Mac:
#   docker buildx build --platform linux/amd64 -t alm-chat:1.0.0 --load .

FROM python:3.11-slim-bookworm

# Tesseract with Hebrew + English: reads the exact text in screenshots.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-heb tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models

WORKDIR /app

# CPU-only PyTorch first: the default Linux wheel pulls ~3 GB of CUDA libraries.
# requirements.txt pins torch==2.10.0, which this 2.10.0+cpu build satisfies.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 \
    && pip install -r requirements.txt

# Bake the embedding model into the image, so it runs on a network without Hugging Face access.
# The reranker is off by default; pass --build-arg RERANKER_MODEL=Qwen/Qwen3-Reranker-0.6B to bake it too.
ARG EMBEDDING_MODEL=microsoft/harrier-oss-v1-0.6b
ARG RERANKER_MODEL=
RUN python -c "import sys; from huggingface_hub import snapshot_download; [snapshot_download(m) for m in sys.argv[1:] if m]" \
        "$EMBEDDING_MODEL" "$RERANKER_MODEL" \
    && chmod -R a+rX /opt/models

COPY app.py ingest.py ./
COPY rag/ rag/
COPY .streamlit/config.toml .streamlit/config.toml

# Run as a regular user; the knowledge base lives in a volume at /data.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data \
    && chown app:app /data
USER app

# Offline: never contact Hugging Face, and no usage statistics from Streamlit or Chroma.
ENV EMBEDDING_MODEL=$EMBEDDING_MODEL \
    KB_DIR=/data/knowledge_base \
    DEVICE=cpu \
    LLM_BASE_URL=http://host.docker.internal:11434/v1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    ANONYMIZED_TELEMETRY=False \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

VOLUME ["/data"]
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py"]

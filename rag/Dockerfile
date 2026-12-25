# Chungamama RAG / assistant service (FastAPI, port 9000, internal only).
# Published as joe640/chungamama-rag by .github/workflows/deploy.yml.
# Also used by the compose `seed` one-shot service
# (command: python seed_if_empty.py).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    TOKENIZERS_PARALLELISM=false \
    OLLAMA_MODEL=llama3.2 \
    OLLAMA_NUM_PREDICT=220 \
    ASR_MODEL=openai/whisper-small

# ffmpeg/libsndfile for audio (ASR/TTS), curl for debugging/health.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# CPU-only torch first (the default PyPI wheel pulls several GB of
# CUDA libs). torch is then EXCLUDED from the requirements install:
# requirements.txt pins torch==<version>, and the CPU wheel's version
# is <version>+cpu, which pip does not accept as satisfying the pin —
# without the exclusion pip replaces it with the CUDA build.
# Dependencies before code so code changes stay cached.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    grep '^torch==' requirements.txt | tr -d '\r' > /tmp/torch-pin.txt \
    && sed "s/^torch==\(.*\)/torch==\1+cpu/" /tmp/torch-pin.txt > /tmp/torch-cpu.txt \
    && pip install -r /tmp/torch-cpu.txt --index-url "$TORCH_INDEX" \
    && grep -v '^torch==' requirements.txt | tr -d '\r' > /tmp/requirements-notorch.txt \
    && pip install -r /tmp/requirements-notorch.txt

COPY service.py rag_core.py mt.py asr.py tts.py \
     ingest.py ingest_pdf.py ingest_own.py query.py seed_if_empty.py \
     moh216_chunks.json own_chunks.json own_chunks_sw.json \
     env.example README.md ./

# HF models (bge-m3, NLLB, Whisper, TTS) download into /models/hf on
# first use — mount a volume there so restarts don't re-download GBs.
RUN useradd --system --uid 10001 --create-home appuser \
    && mkdir -p /models/hf \
    && chown -R appuser /models /srv

USER appuser
EXPOSE 9000

# Long start period: first boot downloads/loads models and warms up
# MT + Ollama + ASR + TTS in the background.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:9000/health',timeout=4).status==200 else 1)"

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "9000"]

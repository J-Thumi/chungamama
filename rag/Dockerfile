FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# CPU-only torch first (the default PyPI wheel pulls several GB of CUDA libs).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install torch --index-url "$TORCH_INDEX" \
    && pip install -r requirements.txt

COPY service.py rag_core.py mt.py asr.py tts.py \
     ingest.py ingest_pdf.py ingest_own.py query.py \
     moh216_chunks.json own_chunks.json own_chunks_sw.json \
     env.example README.md ./

RUN useradd --system --uid 10001 --create-home appuser \
    && mkdir -p /models/hf \
    && chown -R appuser /models /srv

USER appuser
EXPOSE 9000

HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:9000/health',timeout=4).status==200 else 1)"

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "9000"]

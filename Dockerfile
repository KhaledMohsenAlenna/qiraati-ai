# syntax=docker/dockerfile:1.7
# Qiraati web app: FastAPI + static frontend + quran-muaalem (Wav2Vec2-BERT multi-level CTC), CPU by default.
#
#   docker compose up --build                     # http://localhost:8000  (+ https://<LAN-IP>:8443 for phone mics)
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 -t qiraati:gpu .   # CUDA torch
#
# The model weights (~2.4 GB) are not baked in: they download from the Hugging Face Hub on first start into the
# /data/hf volume and are reused afterwards (mount an existing HF cache there to skip the download).

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- build: wheels into a prefix
FROM python:${PYTHON_VERSION}-slim AS build
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src

# heavy, rarely-changing layers first: torch (CPU wheels unless TORCH_INDEX says otherwise), then the model stack
RUN pip install --prefix=/install --index-url ${TORCH_INDEX} "torch==2.*"
RUN pip install --prefix=/install \
        "transformers>=4.45,<6" "quran-transcript==0.7.2" diff-match-patch rich \
        numpy scipy pandas soundfile \
        "fastapi>=0.110" "uvicorn>=0.29" "python-multipart>=0.0.9" "segno>=1.5" "cryptography>=41"
# quran-muaalem's metadata pins nemo-toolkit[asr] (training only, several GB) and quran-transcript>=0.7.4; its
# inference path imports neither, and this pipeline is pinned to quran-transcript 0.7.2 (tajweed_eval/pins.py)
RUN pip install --prefix=/install --no-deps "quran-muaalem==0.4.2"

# the app itself, as a regular (non-editable) install: proves the package data is complete
COPY pyproject.toml ./
COPY tajweed_eval ./tajweed_eval
COPY qiraati ./qiraati
RUN pip install --prefix=/install --no-deps . \
 && find /install -name "__pycache__" -type d -prune -exec rm -rf {} + \
 && find /install -path "*/tajweed_eval/eval/test_*.py" -delete

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime
LABEL org.opencontainers.image.title="qiraati" \
      org.opencontainers.image.description="Quran recitation, qira'at (Hafs / Warsh / Shu'bah) and tajweed feedback"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOST=0.0.0.0 PORT=8000 \
    HF_HOME=/data/hf \
    QIRAATI_CACHE=/data/cache \
    QIRAATI_CAL_DIR=/data/cal \
    QIRAATI_HAFS_JUDGE=/app/judges/hafs_shatibiyya.json \
    QIRAATI_BACKEND=muaalem \
    QIRAATI_PRELOAD=1 \
    OMP_NUM_THREADS=4
COPY --from=build /install /usr/local
COPY notebooks/stage3_out/judge.json /app/judges/hafs_shatibiyya.json
RUN useradd --create-home --uid 10001 qiraati \
 && mkdir -p /data/hf /data/cache /data/cal && chown -R qiraati:qiraati /data /app
USER qiraati
WORKDIR /app
VOLUME ["/data"]
# 8000 http; 8443 https (self-signed, only when QIRAATI_HTTPS_PORT is set: phones need https for the microphone)
EXPOSE 8000 8443
# healthy once the server answers; the model may still be loading (see "model" in /api/health)
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health', timeout=4)" || exit 1
CMD ["qiraati-web"]

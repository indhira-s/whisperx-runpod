FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PIP_NO_CACHE_DIR=1

# system deps: python, ffmpeg (audio decode), tesseract (coach-name OCR), sshd (control channel)
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3.11-dev python3-pip \
      ffmpeg tesseract-ocr \
      openssh-server curl ca-certificates git \
 && rm -rf /var/lib/apt/lists/* \
 && ln -sf /usr/bin/python3.11 /usr/bin/python

# fast, deterministic installs with uv
RUN python -m pip install --no-cache-dir --upgrade pip uv

# torch/torchaudio for CUDA 12.4, then the whisperx stack
RUN uv pip install --system --python python \
      --extra-index-url https://download.pytorch.org/whl/cu124 \
      torch torchaudio \
 && uv pip install --system --python python \
      whisperx pytesseract pillow

# sanity: fail the build if the stack can't import
RUN python -c "import whisperx, pytesseract, PIL, torch; print('image imports OK', torch.__version__)"

COPY worker.py /workspace/worker.py
COPY start.sh /start.sh
RUN chmod +x /start.sh && mkdir -p /workspace /run/sshd

WORKDIR /workspace
CMD ["/start.sh"]

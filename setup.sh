#!/bin/bash
# One-time setup: whisper.cpp engine, Whisper model, Python environment.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="models/ggml-large-v3-turbo-q5_0.bin"
MODEL_URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"

if ! command -v whisper-cli >/dev/null 2>&1; then
  echo "[setup] installing whisper.cpp engine (prebuilt, no compiling)"
  brew install whisper.cpp
fi

if [ ! -f "$MODEL" ]; then
  echo "[setup] downloading Whisper large-v3-turbo (~547 MB)"
  mkdir -p models
  curl -L --fail --progress-bar -o "$MODEL.part" "$MODEL_URL"
  mv "$MODEL.part" "$MODEL"
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "[setup] creating Python environment"
  python3 -m venv .venv
fi

.venv/bin/pip install -q --no-cache-dir --upgrade pip
.venv/bin/pip install -q --no-cache-dir numpy sounddevice pyobjc-framework-Quartz pyobjc-framework-AVFoundation

echo
echo "[setup] done"
.venv/bin/python whisper.py --doctor || true

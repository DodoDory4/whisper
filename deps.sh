#!/bin/bash
# Python packages + models Whisper needs. Used by install.sh and update.sh; safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"
for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do [ -x "$b" ] && eval "$("$b" shellenv)"; done

[ -x .venv/bin/python ] || "$(brew --prefix)/opt/python@3.13/bin/python3.13" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q numpy sounddevice pyobjc-framework-Quartz pyobjc-framework-Cocoa pyobjc-framework-AVFoundation

mkdir -p models
get() {  # name url
  if [ ! -f "models/$1" ]; then
    echo "   downloading $1"
    curl -L --fail --progress-bar -o "models/$1.part" "$2"
    mv "models/$1.part" "models/$1"
  fi
}
HF=https://huggingface.co
get ggml-parakeet-tdt-0.6b-v3-q8_0.bin "$HF/ggml-org/parakeet-GGUF/resolve/main/ggml-parakeet-tdt-0.6b-v3-q8_0.bin"
get ggml-large-v3-turbo-q5_0.bin       "$HF/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
get ggml-silero-v5.1.2.bin             "$HF/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin"
# Offline grammar fixer (used when there are no API keys). Gemma: best on Dutch in our 25 Nov test.
if [ $(( $(sysctl -n hw.memsize) / 1073741824 )) -ge 8 ]; then
  get gemma-3-4b-it-Q4_K_M.gguf "$HF/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf"
fi

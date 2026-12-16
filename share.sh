#!/bin/bash
# Makes Whisper.zip on your Desktop to give to someone else (code only, ~100 KB;
# the installer downloads the models). Your recordings and settings stay here.
set -euo pipefail
cd "$(dirname "$0")"
OUT="$HOME/Desktop/Whisper.zip"
TMP="$(mktemp -d)/Whisper"
mkdir -p "$TMP"
rsync -a --exclude ".venv" --exclude "models" --exclude ".clips" --exclude ".bench" \
      --exclude ".whisper-state.json" --exclude ".whisper.lock" --exclude ".murmur-state.json" --exclude ".murmur.lock" --exclude "__pycache__" \
      --exclude "*.log" --exclude "HANDOFF.md" --exclude "share.sh" ./ "$TMP/"
rm -f "$OUT"
(cd "$(dirname "$TMP")" && zip -qr "$OUT" Whisper)
echo "made $OUT ($(du -h "$OUT" | cut -f1))"

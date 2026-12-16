#!/bin/bash
# Makes Murmur.zip on your Desktop to give to someone else (code only, ~100 KB;
# the installer downloads the models). Your recordings and settings stay here.
set -euo pipefail
cd "$(dirname "$0")"
OUT="$HOME/Desktop/Murmur.zip"
TMP="$(mktemp -d)/Murmur"
mkdir -p "$TMP"
rsync -a --exclude ".venv" --exclude "models" --exclude ".clips" --exclude ".bench" \
      --exclude ".murmur-state.json" --exclude ".murmur.lock" --exclude "__pycache__" \
      --exclude "*.log" --exclude "HANDOFF.md" --exclude "share.sh" ./ "$TMP/"
rm -f "$OUT"
(cd "$(dirname "$TMP")" && zip -qr "$OUT" Murmur)
echo "made $OUT ($(du -h "$OUT" | cut -f1))"

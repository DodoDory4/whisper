#!/bin/bash
# Builds ~/Applications/Murmur.app, a tiny wrapper so macOS permissions say "Murmur".
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$HOME/Applications/Murmur.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"
clang -O2 -o "$APP/Contents/MacOS/Murmur" "$ROOT/app/launcher.c" \
  -DMURMUR_PYTHON="\"$ROOT/.venv/bin/python\"" \
  -DMURMUR_SCRIPT="\"$ROOT/murmur.py\"" \
  -DMURMUR_DIR="\"$ROOT\""

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Murmur</string>
    <key>CFBundleDisplayName</key><string>Murmur</string>
    <key>CFBundleIdentifier</key><string>com.murmur.dictation</string>
    <key>CFBundleExecutable</key><string>Murmur</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>LSUIElement</key><true/>
    <key>LSMinimumSystemVersion</key><string>13.0</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>Murmur listens while you hold the hotkey and turns your speech into text.</string>
</dict>
</plist>
PLIST

codesign --force --sign - "$APP"
echo "built $APP"

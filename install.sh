#!/bin/bash
# Whisper installer for a new Mac. Run it once in Terminal:   bash install.sh
# It installs the engine, downloads the models (~3.4 GB), builds Whisper.app,
# walks through the macOS permissions and makes Whisper start at login.
set -euo pipefail

say_step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }
ask_enter() { read -r -p "   $1 Press Enter to continue… " _ </dev/tty; }

SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/Whisper"
LABEL="com.whisper.dictation"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
APP="$HOME/Applications/Whisper.app"
LOG="$HOME/Library/Logs/whisper.log"

# ---------------------------------------------------------------- checks
say_step "1/7  Checking this Mac"
if [ "$(uname -m)" != "arm64" ]; then
  echo "   This Mac has an Intel chip. Whisper works, but Dutch will be slow (5-10 s per take)."
  ask_enter "Continue anyway?"
fi
mem_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
echo "   Memory: ${mem_gb} GB"
if [ "$mem_gb" -lt 8 ]; then
  echo "   Less than 8 GB memory: the grammar fixer will be switched off."
fi

# Stop an older copy first (re-running the installer is safe).
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
pkill -f "$DEST/whisper.py" 2>/dev/null || true

# Copy Whisper to a fixed place (not Downloads).
if [ "$SRC" != "$DEST" ]; then
  mkdir -p "$DEST"
  rsync -a --exclude ".venv" --exclude ".clips" --exclude ".bench" --exclude ".whisper.lock" \
        --exclude "__pycache__" "$SRC/" "$DEST/"
fi
cd "$DEST"
# Dutch-friendly grammar fixer (tested 25 Nov: fixes dt-mistakes, never rejected).
sed -i '' 's|^model = "models/qwen2.5-3b-instruct-q4_k_m.gguf"|model = "models/gemma-3-4b-it-Q4_K_M.gguf"|' config.toml

# ---------------------------------------------------------------- engine
say_step "2/7  Installing the speech engine (Homebrew)"
if ! command -v brew >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/brew ] && [ ! -x /usr/local/bin/brew ]; then
  echo "   Homebrew is not installed yet. It will ask for this Mac's password."
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi
for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do [ -x "$b" ] && eval "$("$b" shellenv)"; done
brew install whisper-cpp llama.cpp python@3.13

# ---------------------------------------------------------------- python
say_step "3/7  Setting up Python"
PY="$(brew --prefix)/opt/python@3.13/bin/python3.13"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q numpy sounddevice pyobjc-framework-Quartz pyobjc-framework-Cocoa pyobjc-framework-AVFoundation

# ---------------------------------------------------------------- models
say_step "4/7  Downloading the models (~3.4 GB, a few minutes)"
mkdir -p models
get() {  # name url
  if [ ! -f "models/$1" ]; then
    echo "   $1"
    curl -L --fail --progress-bar -o "models/$1.part" "$2"
    mv "models/$1.part" "models/$1"
  fi
}
HF=https://huggingface.co
get ggml-large-v3-turbo-q5_0.bin "$HF/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
get ggml-small-q5_1.bin          "$HF/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin"
get ggml-silero-v5.1.2.bin       "$HF/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin"
if [ "$mem_gb" -ge 8 ]; then
  get gemma-3-4b-it-Q4_K_M.gguf  "$HF/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf"
fi

# First install: start in Dutch. Later runs keep whatever was picked in the menu.
if [ ! -f .whisper-state.json ]; then
  if [ "$mem_gb" -ge 8 ]; then
    echo '{"language": "nl"}' > .whisper-state.json
  else
    echo '{"language": "nl", "cleanup": false}' > .whisper-state.json
  fi
fi

# ---------------------------------------------------------------- app
say_step "5/7  Building Whisper.app"
if [ ! -x "$APP/Contents/MacOS/Whisper" ]; then
  # Built once only: rebuilding can make macOS forget the permissions.
  xcode-select -p >/dev/null 2>&1 || { echo "   Installing Apple's command line tools…"; xcode-select --install; ask_enter "When that install has finished,"; }
  ./app/build.sh
else
  echo "   Already built (kept, so the permissions stay)."
fi

# ---------------------------------------------------------------- permissions
say_step "6/7  Permissions (only once)"
cat <<'TXT'
   Whisper needs two switches in System Settings. A Settings window and a
   Finder window with Whisper in it will open now.

   1. In "Accessibility": click +, pick Whisper (in your Applications folder
      inside your home folder), make sure its switch is ON.
   2. Click "Input Monitoring" in the list on the left and do the same.
TXT
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
open -R "$APP"
ask_enter "When both switches are ON,"
open "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
ask_enter "Double-check Input Monitoring shows Whisper ON."

echo "   Starting Whisper once. If it asks for the microphone, click Allow."
: > "$LOG"
open "$APP"
for _ in $(seq 1 90); do
  sleep 1
  grep -q "ready" "$LOG" 2>/dev/null && break
  grep -q "no keyboard access" "$LOG" 2>/dev/null && break
done
if grep -q "no keyboard access" "$LOG"; then
  echo "   Whisper still has no keyboard access. Check both switches, then run this installer again."
  exit 1
fi
ask_enter "If a microphone question popped up, click Allow."
pkill -TERM -f "$DEST/whisper.py" 2>/dev/null || true
sleep 3

# ---------------------------------------------------------------- autostart
say_step "7/7  Start Whisper automatically at login"
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PLISTEOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key><string>$LABEL</string>
	<key>ProgramArguments</key><array><string>$APP/Contents/MacOS/Whisper</string></array>
	<key>RunAtLoad</key><true/>
	<key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
	<key>ThrottleInterval</key><integer>30</integer>
	<key>ProcessType</key><string>Interactive</string>
	<key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
	<key>StandardOutPath</key><string>$LOG</string>
	<key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
PLISTEOF
launchctl bootstrap "gui/$(id -u)" "$PLIST"
for _ in $(seq 1 90); do sleep 1; tail -3 "$LOG" | grep -q "ready" && break; done

if tail -5 "$LOG" | grep -q "ready"; then
  printf '\n\033[1mWhisper is ready.\033[0m\n'
  echo "   Hold the RIGHT Option key (⌥), speak, let go. The text is typed where your cursor is."
  echo "   Menu bar 🎙: switch Nederlands / English / Auto, or turn the grammar fixer off."
else
  echo "   Whisper did not report ready. Last lines of the log:"
  tail -15 "$LOG"
fi

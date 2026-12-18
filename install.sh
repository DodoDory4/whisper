#!/bin/bash
# Whisper installer for a new Mac. Run it once in Terminal:
#   git clone https://github.com/DodoDory4/whisper.git ~/Whisper && bash ~/Whisper/install.sh
# It installs the engine, downloads the models (~3.5 GB), builds Whisper.app,
# walks through the macOS permissions, makes Whisper start at login and keeps it
# up to date from GitHub. Re-running it is safe. It also replaces an old "Murmur" install.
set -euo pipefail

say_step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }
# Without a terminal (e.g. run by a coding agent) the installer never waits for Enter.
HAVE_TTY=no; { : </dev/tty; } 2>/dev/null && HAVE_TTY=yes
ask_enter() { if [ "$HAVE_TTY" = yes ]; then read -r -p "   $1 Press Enter to continue… " _ </dev/tty; fi; }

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
# Old name "Murmur": stop it for now. It is only removed once Whisper works (end of this script),
# so a failed install leaves Murmur in place (it comes back at the next login).
launchctl bootout "gui/$(id -u)/com.murmur.dictation" 2>/dev/null || true
pkill -f "$HOME/Murmur/murmur.py" 2>/dev/null || true

# Copy Whisper to a fixed place (not Downloads).
if [ "$SRC" != "$DEST" ]; then
  mkdir -p "$DEST"
  rsync -a --exclude ".venv" --exclude ".clips" --exclude ".bench" --exclude ".whisper.lock" \
        --exclude "__pycache__" "$SRC/" "$DEST/"
fi
cd "$DEST"
# Reuse models from an old Murmur install (APFS clone: no extra disk space).
if [ -d "$HOME/Murmur/models" ]; then
  mkdir -p models
  for f in "$HOME/Murmur/models/"*; do
    if [ -f "$f" ] && [ ! -e "models/$(basename "$f")" ]; then cp -c "$f" models/ || cp "$f" models/; fi
  done
fi
# This Mac's own settings (not in git, so updates never clash with them).
if [ ! -f config.local.toml ]; then
  if [ "$mem_gb" -ge 8 ]; then
    # Dutch-friendly offline grammar fixer (tested 25 Nov: fixes dt-mistakes, never rejected).
    printf '[cleanup]\nmodel = "models/gemma-3-4b-it-Q4_K_M.gguf"\n' > config.local.toml
  else
    printf '[cleanup]\nenabled = false\n' > config.local.toml
  fi
fi

# ---------------------------------------------------------------- engine
say_step "2/7  Installing the speech engine (Homebrew)"
if ! command -v brew >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/brew ] && [ ! -x /usr/local/bin/brew ]; then
  echo "   Homebrew is not installed yet. It will ask for this Mac's password."
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi
for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do [ -x "$b" ] && eval "$("$b" shellenv)"; done
brew install whisper.cpp llama.cpp python@3.13
brew upgrade whisper.cpp llama.cpp ggml 2>/dev/null || true   # Parakeet needs whisper.cpp 1.9.6+

# ---------------------------------------------------------------- python + models
say_step "3/7  Setting up Python"
say_step "4/7  Downloading the models (~3.5 GB, a few minutes)"
bash deps.sh

# First install: Auto (English / Nederlands). Later runs keep whatever was picked in the menu.
[ -f .whisper-state.json ] || echo '{"language": "auto"}' > .whisper-state.json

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

echo "   Starting Whisper. If it asks for the microphone, click Allow."
for try in $(seq 1 30); do  # retries every ~20 s for up to 10 minutes until both switches are ON
  : > "$LOG"
  open --env WHISPER_INSTALLING=1 "$APP"
  for _ in $(seq 1 20); do
    sleep 1
    grep -qE "ready —|no keyboard access" "$LOG" 2>/dev/null && break
  done
  grep -q "ready —" "$LOG" && break
  [ "$try" = 1 ] && echo "   Waiting until Whisper is ON in both Accessibility and Input Monitoring…"
  pkill -TERM -f "$DEST/whisper.py" 2>/dev/null || true
  sleep 1
done
if ! grep -q "ready —" "$LOG"; then
  echo "   Whisper still has no keyboard access. Check both switches, then run this installer again."
  tail -5 "$LOG"
  exit 1
fi
if [ "$HAVE_TTY" = yes ]; then ask_enter "If a microphone question popped up, click Allow."; else sleep 20; fi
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
: > "$LOG"
launchctl bootstrap "gui/$(id -u)" "$PLIST"

# Auto-update from GitHub every 6 hours (only for a git checkout).
UPLABEL="com.whisper.update"
UPPLIST="$HOME/Library/LaunchAgents/$UPLABEL.plist"
launchctl bootout "gui/$(id -u)/$UPLABEL" 2>/dev/null || true
if [ -d "$DEST/.git" ]; then
  git rev-parse HEAD > .git/whisper-applied  # update.sh: this version is installed and working
  cat > "$UPPLIST" <<PLISTEOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key><string>$UPLABEL</string>
	<key>ProgramArguments</key><array><string>/bin/bash</string><string>$DEST/update.sh</string></array>
	<key>RunAtLoad</key><true/>
	<key>StartInterval</key><integer>21600</integer>
	<key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
	<key>StandardOutPath</key><string>$HOME/Library/Logs/whisper-update.log</string>
	<key>StandardErrorPath</key><string>$HOME/Library/Logs/whisper-update.log</string>
</dict>
</plist>
PLISTEOF
  launchctl bootstrap "gui/$(id -u)" "$UPPLIST"
  echo "   Auto-update is on (checks GitHub every 6 hours)."
fi
for _ in $(seq 1 90); do sleep 1; grep -q "ready —" "$LOG" && break; done

if grep -q "ready —" "$LOG"; then
  # Whisper works: now remove the old Murmur install for good.
  rm -rf "$HOME/Applications/Murmur.app" "$HOME/Library/LaunchAgents/com.murmur.dictation.plist"
  if [ -d "$HOME/Murmur" ]; then
    old="Murmur-old-$(date +%s)"
    mv "$HOME/Murmur" "$HOME/.Trash/$old" 2>/dev/null || mv "$HOME/Murmur" "$HOME/$old"
  fi
  printf '\n\033[1mWhisper is ready.\033[0m\n'
  echo "   Hold the RIGHT Option key (⌥), speak, let go. The text is typed where your cursor is."
  echo "   Menu bar 🎙: Auto (English / Nederlands) by default, or pin one language."
else
  echo "   Whisper did not report ready. Last lines of the log:"
  tail -15 "$LOG"
fi

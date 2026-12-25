#!/bin/bash
# Auto-update, run every 6 hours by the com.whisper.update LaunchAgent (made by install.sh).
# Pulls the newest Whisper from GitHub, fetches new packages/models and restarts Whisper.
# If the new version doesn't start, it rolls back and skips that version.
# Does nothing when already up to date. Log: ~/Library/Logs/whisper-update.log
set -euo pipefail
LOG="$HOME/Library/Logs/whisper.log"
LABEL="gui/$(id -u)/com.whisper.dictation"

restart_ok() {  # restart Whisper and wait up to 90 s for a fresh "ready —" line
  local start
  start=$( [ -f "$LOG" ] && wc -c < "$LOG" || echo 0)
  launchctl kickstart -k "$LABEL"
  for _ in $(seq 1 90); do
    sleep 1
    tail -c +"$((start + 1))" "$LOG" 2>/dev/null | grep -q "ready —" && return 0
  done
  return 1
}

fetch_newest() {  # right after waking up or logging in there is often no network yet: keep trying for 3 minutes
  for _ in $(seq 1 18); do
    git fetch -q origin 2>/dev/null && return 0
    sleep 10
  done
  git fetch -q origin  # last try; this one says what is wrong
}

main() {  # in a function so bash has read the whole file before git changes it
  cd "$(dirname "$0")"
  local applied bad target
  applied=$(cat .git/whisper-applied 2>/dev/null || git rev-parse HEAD)
  bad=$(cat .git/whisper-bad 2>/dev/null || true)
  fetch_newest
  target=$(git rev-parse "@{u}")
  if [ "${1:-}" != "--force" ]; then
    [ "$target" != "$applied" ] || exit 0
    [ "$target" != "$bad" ] || exit 0
  fi
  echo "$(date '+%F %T') updating $(git rev-parse --short "$applied") -> $(git rev-parse --short "$target")"
  git merge -q --ff-only "$target"
  bash deps.sh  # if this fails (no wifi), the next run tries again
  if restart_ok; then
    echo "$target" > .git/whisper-applied
    echo "$(date '+%F %T') updated and restarted"
  else
    echo "$(date '+%F %T') new version did not start; back to $(git rev-parse --short "$applied")"
    echo "$target" > .git/whisper-bad
    git reset -q --hard "$applied"
    restart_ok || true
    exit 1
  fi
}
main "$@"
exit

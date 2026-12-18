#!/bin/bash
# Auto-update, run every 6 hours by the com.whisper.update LaunchAgent (made by install.sh).
# Pulls the newest Whisper from GitHub, fetches new packages/models, restarts Whisper.
# Does nothing when already up to date. Log: ~/Library/Logs/whisper-update.log
set -euo pipefail
main() {  # in a function so bash has read the whole file before git pull changes it
  cd "$(dirname "$0")"
  local before
  before=$(git rev-parse HEAD)
  git pull -q --ff-only
  [ "$(git rev-parse HEAD)" != "$before" ] || [ "${1:-}" = "--force" ] || exit 0
  echo "$(date '+%F %T') updating $(git rev-parse --short "$before") -> $(git rev-parse --short HEAD)"
  bash deps.sh
  launchctl kickstart -k "gui/$(id -u)/com.whisper.dictation"
  echo "$(date '+%F %T') updated and restarted"
}
main "$@"
exit

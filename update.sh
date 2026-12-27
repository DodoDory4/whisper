#!/bin/bash
# Keeps Whisper running and up to date. Run at login and every 6 hours by the com.whisper.update
# LaunchAgent (made by install.sh). Every run:
#   1. heals: a Whisper that died (and was not quit by you) is started again; if it cannot
#      start, the version before it is put back.
#   2. updates: a new version from GitHub is installed at a moment when nobody is dictating or
#      typing, and kept only if it starts well ("ready —" in Whisper's log, and still the same
#      process 8 seconds later). If not, the old version comes back. A version that failed
#      twice is skipped until there is a newer one.
# Prints nothing when all is well. Log: ~/Library/Logs/whisper-update.log
#   update.sh --force      install the newest version now, also one that was tried before
#   update.sh --rollback   go back to the version before this one, and stay there
set -uo pipefail
LOG="$HOME/Library/Logs/whisper.log"
LABEL="gui/$(id -u)/com.whisper.dictation"
LOCK=.git/whisper-updating

say() { echo "$(date '+%F %T') $*"; }
short() { git rev-parse --short "$1" 2>/dev/null || echo "$1"; }
keep() { printf '%s\n' "$2" > "$1.new" && mv -f "$1.new" "$1"; }  # a small file, written in one step

app() {  # what macOS says about Whisper: "pid 123", "quit" (you quit it), "dead", or "absent" (not installed)
  local out pid code
  out=$(launchctl print "$LABEL" 2>/dev/null) || { echo absent; return; }
  pid=$(printf '%s\n' "$out" | awk '$1 == "pid" && $2 == "=" {print $3; exit}')
  if [ -n "$pid" ]; then echo "pid $pid"; return; fi
  code=$(printf '%s\n' "$out" | awk -F' = ' '/last exit code = / {print $2; exit}')
  case "$code" in 0|"(never exited)"|"") echo quit ;; *) echo dead ;; esac
}

alive() {  # running, and the same process 40 s later (macOS starts a Whisper that keeps dying again every 30 s)
  local a b
  a=$(app); case "$a" in pid*) ;; *) return 1 ;; esac
  sleep 40
  b=$(app); [ "$a" = "$b" ]
}

log_size() { if [ -f "$LOG" ]; then wc -c < "$LOG" | tr -d ' '; else echo 0; fi; }

start_ok() {  # (re)start Whisper; good only if it says "ready —" within 90 s and is the same process 8 s later
  local from a b
  from=$(log_size)
  launchctl kickstart -k "$LABEL" 2>/dev/null || return 1
  for _ in $(seq 1 90); do
    sleep 1
    [ "$(log_size)" -ge "$from" ] || from=0  # the log was started anew
    tail -c +"$((from + 1))" "$LOG" 2>/dev/null | grep -q "ready —" && break
  done
  tail -c +"$((from + 1))" "$LOG" 2>/dev/null | grep -q "ready —" || return 1
  a=$(app); sleep 8; b=$(app)
  case "$a" in pid*) [ "$a" = "$b" ] ;; *) return 1 ;; esac
}

quiet() {  # nobody dictated (Whisper's log) or touched the keyboard or mouse in the last minute
  local idle
  [ $(( $(date +%s) - $(stat -f %m "$LOG" 2>/dev/null || echo 0) )) -ge 60 ] || return 1
  idle=$(ioreg -c IOHIDSystem 2>/dev/null | awk '/HIDIdleTime/ {print int($NF / 1000000000); exit}')
  [ -z "$idle" ] || [ "$idle" -ge 60 ]
}

wait_quiet() {  # up to half an hour
  for _ in $(seq 1 120); do
    quiet && return 0
    sleep 15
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

go_to() { git reset -q --hard "$1" && bash deps.sh; }  # this version's code and what it needs

failed() {  # one more failed start of this version; the second one puts it aside
  echo "$1" >> .git/whisper-tries
  if [ "$(grep -c "^$1\$" .git/whisper-tries)" -ge 2 ]; then
    keep .git/whisper-bad "$1"
    rm -f .git/whisper-tries
    say "$(short "$1") failed twice; it is skipped until there is a newer version"
  fi
}

main() {  # in a function, so bash has read the whole file before git changes it
  cd "$(dirname "$0")" || exit 1
  local mode=${1:-} head applied previous bad target other back

  # One run at a time. A lock left by a run that was cut off (its process is gone, or it is over 3 hours old) is taken over.
  if ! mkdir "$LOCK" 2>/dev/null; then
    other=$(cat "$LOCK/pid" 2>/dev/null || true)
    if [ -n "$other" ] && kill -0 "$other" 2>/dev/null && [ -z "$(find "$LOCK" -maxdepth 0 -mmin +180 2>/dev/null)" ]; then
      exit 0
    fi
    rm -rf "$LOCK"
    mkdir "$LOCK" || exit 1
  fi
  echo $$ > "$LOCK/pid"
  trap 'rm -rf "$LOCK"' EXIT

  head=$(git rev-parse HEAD) || exit 1
  applied=$(cat .git/whisper-applied 2>/dev/null || echo "$head")   # the version that was last seen starting well
  previous=$(cat .git/whisper-previous 2>/dev/null || true)         # the one before it
  bad=$(cat .git/whisper-bad 2>/dev/null || true)
  back=$previous                                 # where to go back to when this version does not start:
  [ "$head" = "$applied" ] || back=$applied      # (an update that was left half done goes back to where it came from)

  if [ "$mode" = --rollback ]; then
    if [ -z "$back" ] || [ "$back" = "$head" ]; then say "there is no version to go back to"; exit 1; fi
    say "going back $(short "$head") -> $(short "$back")"
    if go_to "$back" && start_ok; then
      keep .git/whisper-applied "$back"; keep .git/whisper-bad "$head"; rm -f .git/whisper-previous
      say "back on $(short "$back"); $(short "$head") is skipped until there is a newer version"
      exit 0
    fi
    say "$(short "$back") did not start; back on $(short "$head")"
    go_to "$head"; start_ok
    exit 1
  fi

  # 1. Heal.
  if ! alive && ! alive; then  # (looked at twice: something else may just have restarted it)
    case "$(app)" in
      absent) exit 0 ;;                           # not installed as a service: nothing to look after
      quit) [ "$mode" = --force ] || exit 0 ;;    # you quit Whisper: it stays quit, and no new version can be tried
    esac
    say "Whisper is not running; starting it"
    if bash deps.sh && start_ok; then
      say "Whisper runs again"
    elif [ -n "$back" ] && [ "$back" != "$head" ]; then
      say "it does not start; going back to $(short "$back")"
      if go_to "$back" && start_ok; then
        keep .git/whisper-applied "$back"; rm -f .git/whisper-previous
        failed "$head"
        say "Whisper runs again, on $(short "$back")"
        exit 0
      fi
      say "$(short "$back") does not start either; back on $(short "$head")"
      go_to "$head"
      exit 1
    else
      say "Whisper does not start, and there is no older version to go back to"
      exit 1
    fi
  fi

  # 2. Update.
  if fetch_newest; then
    target=$(git rev-parse "@{u}") || exit 1
  elif [ "$head" != "$applied" ]; then
    target=$head  # no network, but an update was left half done: finish that one
  else
    exit 1
  fi
  if [ "$mode" != --force ]; then
    if [ "$head" = "$applied" ] && git merge-base --is-ancestor "$target" "$applied" 2>/dev/null; then exit 0; fi
    [ "$target" != "$bad" ] || exit 0
    if ! wait_quiet; then
      say "$(short "$target") waits: someone was dictating or typing for half an hour; the next run tries again"
      exit 0
    fi
  fi
  say "updating $(short "$applied") -> $(short "$target")"
  if ! git merge -q --ff-only "$target"; then
    say "this copy of Whisper was changed by hand, so it is not updated (git says why, above)"
    exit 1
  fi
  if ! bash deps.sh; then
    say "could not get what $(short "$target") needs (no network?); back to $(short "$applied"), the next run tries again"
    git reset -q --hard "$applied"
    exit 1
  fi
  if start_ok; then
    [ "$applied" = "$(git rev-parse HEAD)" ] || keep .git/whisper-previous "$applied"
    keep .git/whisper-applied "$(git rev-parse HEAD)"
    rm -f .git/whisper-tries
    say "updated and restarted"
    exit 0
  fi
  say "$(short "$target") did not start; back to $(short "$applied")"
  go_to "$applied"
  if start_ok; then
    failed "$target"
  else
    say "$(short "$applied") does not start right now either, so the new version is not to blame; the next run tries again"
  fi
  exit 1
}
main "$@"
exit

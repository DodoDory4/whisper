#!/bin/bash
# Checks update.sh in a throwaway folder: fake server (a local git repo), fake launchctl (a
# Whisper that starts, dies or was quit, as each check needs), fake deps.sh, fake ioreg and stat
# (someone typing or dictating) and a fast fake sleep. Touches nothing outside its own temp folder.
# Usage: bash tests/updater.sh [/path/to/update.sh [/path/to/the/old/update.sh]]
set -u
UPD=${1:-$(cd "$(dirname "$0")/.." && pwd)/update.sh}
SRC=$(cd "$(dirname "$UPD")" && pwd)/$(basename "$UPD")
OLD=${2:-}   # the updater that is on the Macs today: checks that it hands over to the new one
T=$(mktemp -d /tmp/updtest.XXXXXX)
trap 'cd /; rm -rf "$T"' EXIT
cd "$T"
REAL_GIT=$(command -v git)
export HOME="$T/home" GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
mkdir -p home/Library/Logs bin
WLOG="$T/home/Library/Logs/whisper.log"

cat > bin/git <<EOF
#!/bin/bash
[ "\${1:-}" = fetch ] && echo x >> "$T/fetches"
exec "$REAL_GIT" "\$@"
EOF
cat > bin/sleep <<EOF
#!/bin/bash
echo "\$1" >> "$T/sleeps"
exec /bin/sleep "\${FAKE_SLEEP:-0.01}"
EOF
cat > bin/stat <<EOF
#!/bin/bash
echo \$(( \$(date +%s) - \${LOG_AGE:-600} ))
EOF
cat > bin/ioreg <<EOF
#!/bin/bash
echo "    | |   \"HIDIdleTime\" = \${IDLE_NS:-600000000000}"
EOF
# Whisper as launchd sees it: $T/loaded (installed), $T/pid (empty: not running), $T/exit (last exit code).
# A version holding a file "broken" dies at once, one holding "dies" says ready and is another process
# at every look, and the version named in $T/breaks stopped starting after it was installed.
cat > bin/launchctl <<EOF
#!/bin/bash
A="\${APPDIR:-$T/app}"
case "\$1" in
  print)
    [ -f "$T/loaded" ] || { echo "Could not find service" >&2; exit 113; }
    if [ -f "\$A/dies" ] && [ -s "$T/pid" ]; then echo \$(( \$(cat "$T/pid") + 1 )) > "$T/pid"; fi
    echo "gui/501/com.whisper.dictation = {"
    if [ -s "$T/pid" ]; then printf '\tstate = running\n\tpid = %s\n' "\$(cat "$T/pid")"; else printf '\tstate = not running\n'; fi
    printf '\tlast exit code = %s\n}\n' "\$(cat "$T/exit")" ;;
  kickstart)
    [ -f "$T/loaded" ] || exit 113
    echo x >> "$T/kicks"
    if [ -f "\$A/broken" ] || [ "\$(cat "$T/breaks" 2>/dev/null)" = "\$("$REAL_GIT" -C "\$A" rev-parse HEAD)" ]; then
      : > "$T/pid"; echo 1 > "$T/exit"
    else
      echo \$(( \$(cat "$T/pidseq") + 100 )) > "$T/pidseq"; cp "$T/pidseq" "$T/pid"
      echo "12-25 00:00:00 [whisper] ready — hold Right Option and talk" >> "$WLOG"
    fi ;;
esac
EOF
chmod +x bin/*
export PATH="$T/bin:$PATH"
for fake in launchctl sleep stat ioreg; do
  [ "$(command -v $fake)" = "$T/bin/$fake" ] || { echo "$fake is not the fake one: stop"; exit 9; }
done
touch loaded; echo 100 > pid; echo 100 > pidseq; echo 0 > exit

DEPS_OK='#!/bin/bash\necho "   (deps.sh ran)"\n'
DEPS_FAIL='#!/bin/bash\necho "   (deps.sh failed)"; exit 1\n'
world() {  # world SEED UPDATER: a fake server with one version on it
  git init -q "$1" && git -C "$1" config user.email t@t && git -C "$1" config user.name t
  cp "$2" "$1/update.sh"; printf "$DEPS_OK" > "$1/deps.sh"
  git -C "$1" add -A && git -C "$1" commit -qm one && git -C "$1" branch -M main
  git clone -q --bare "$1" "$1.git" && git -C "$1" remote add origin "$T/$1.git"
}
release() {  # release SEED NOTE COMMAND...: a new version on the fake server; prints its id
  local seed=$1 note=$2; shift 2
  ( cd "$seed" && eval "$*" && git add -A && git commit -qm "$note" && git push -q origin main ) >/dev/null 2>&1
  git -C "$seed" rev-parse HEAD
}
world seed "$SRC"
git clone -q "$T/seed.git" app
git -C app rev-parse HEAD > app/.git/whisper-applied

fails=0
count() { [ -f "$T/$1" ] && wc -l < "$T/$1" | tr -d ' ' || echo 0; }
run() {  # run LABEL WANT_EXIT [args...]   (RUN_APP: another copy than "app")
  local label=$1 want_exit=$2; shift 2
  rm -f "$T/fetches" "$T/sleeps" "$T/kicks"
  local out code verdict=ok
  out=$("$BASH" "${RUN_APP:-app}/update.sh" "$@" 2>&1); code=$?
  [ "$code" = "$want_exit" ] || { verdict=WRONG; fails=$((fails + 1)); }
  echo "== $label: $verdict (exit $code, $(count fetches) fetches, $(count kicks) restarts)"
  [ -z "$out" ] || echo "$out" | cut -c1-150 | sed 's/^/     | /'
  LAST_OUT=$out
}
want() {  # want DESCRIPTION CONDITION...
  local what=$1; shift
  if "$@"; then echo "     ok: $what"; else echo "     WRONG: $what"; fails=$((fails + 1)); fi
}
says() { echo "$LAST_OUT" | grep -q "$1"; }
down() { mv seed.git gone.git; }
up() { mv gone.git seed.git; }
ver() { git -C "${1:-app}" rev-parse HEAD; }
file() { cat "${2:-app}/.git/whisper-$1" 2>/dev/null; }
first=$(ver)

run "a. up to date, network fine" 0
want "prints nothing, fetched once, no restart" [ -z "$LAST_OUT" -a "$(count fetches)" = 1 -a "$(count kicks)" = 0 ]

down; ( /bin/sleep 1; up ) &
FAKE_SLEEP=0.2 run "b. no network at first, back after 1 s (up to date)" 0
wait
want "prints nothing, tried again" [ -z "$LAST_OUT" -a "$(count fetches)" -ge 2 ]

down
run "c. no network at all" 1
up
want "says what is wrong, once" [ "$(echo "$LAST_OUT" | grep -c "does not appear")" = 1 ]
want "waited 18 times, 10 s each" [ "$(grep -c '^10$' "$T/sleeps")" = 18 ]
want "version untouched, no restart" [ "$(ver)" = "$first" -a "$(file applied)" = "$first" -a "$(count kicks)" = 0 ]

second=$(release seed two 'echo x > newfile')
down; ( /bin/sleep 1; up ) &
FAKE_SLEEP=0.2 run "d. new version, network back after 1 s" 0
wait
want "now on the new version" [ "$(ver)" = "$second" -a "$(file applied)" = "$second" ]
want "remembers the one before, restarted once" [ "$(file previous)" = "$first" -a "$(count kicks)" = 1 ]

run "e. --force when up to date" 0 --force
want "restarted again, the one before is still known" [ "$(count kicks)" = 1 -a "$(file previous)" = "$first" ]

third=$(release seed three 'echo x > broken')
run "f. new version that does not start" 1
want "back on the old one, which runs" [ "$(ver)" = "$second" -a "$(file applied)" = "$second" -a -s "$T/pid" ]
want "not put aside after one failure" [ -z "$(file bad)" ]
run "f2. second try of the same version" 1
want "back again, and now put aside" [ "$(ver)" = "$second" -a "$(file bad)" = "$third" ]
run "f3. next run skips it" 0
want "prints nothing, no restart" [ -z "$LAST_OUT" -a "$(count kicks)" = 0 ]

fourth=$(release seed four 'git rm -q broken; echo x > dies')
run "g. new version that says ready and dies" 1
want "back on the old one" [ "$(ver)" = "$second" -a "$(file applied)" = "$second" -a ! -f app/dies ]

fifth=$(release seed five "git rm -q dies; printf '$DEPS_FAIL' > deps.sh")
run "h. new version whose deps.sh fails" 1
want "back on the old one without a restart" [ "$(ver)" = "$second" -a "$(count kicks)" = 0 ]
want "not held against the version" [ "$(grep -c "$fifth" app/.git/whisper-tries 2>/dev/null || true)" = 0 ]
sixth=$(release seed six "printf '$DEPS_OK' > deps.sh")
run "h2. the next version is fine" 0
want "updated" [ "$(ver)" = "$sixth" -a "$(file applied)" = "$sixth" -a "$(file previous)" = "$second" ]

seventh=$(release seed seven 'echo y > newfile')
IDLE_NS=3000000000 run "i. new version while someone is typing" 0
want "says it waits" says "waits"
want "nothing restarted, looked 120 times" [ "$(ver)" = "$sixth" -a "$(count kicks)" = 0 -a "$(grep -c '^15$' "$T/sleeps")" = 120 ]
LOG_AGE=5 run "i2. new version right after a dictation" 0
want "waits again" [ "$(ver)" = "$sixth" -a "$(count kicks)" = 0 ]
run "i3. a quiet moment" 0
want "updated" [ "$(ver)" = "$seventh" -a "$(file applied)" = "$seventh" ]

: > pid; echo 1 > exit
run "j. Whisper died" 0
want "says it runs again" says "runs again"
want "one restart, running, same version" [ "$(count kicks)" = 1 -a -s "$T/pid" -a "$(ver)" = "$seventh" ]

eighth=$(release seed eight 'echo z > newfile')
: > pid; echo 0 > exit
run "k. Whisper was quit by the user, a new version waits" 0
want "stays quit: prints nothing, no restart, no update" [ -z "$LAST_OUT" -a "$(count kicks)" = 0 -a "$(ver)" = "$seventh" -a ! -s "$T/pid" ]
echo 500 > pid
run "k2. running again" 0
want "updated" [ "$(ver)" = "$eighth" -a "$(file previous)" = "$seventh" ]

echo "$eighth" > breaks; : > pid; echo 1 > exit
run "l. the installed version stopped starting" 0
want "back on the one before, which runs" [ "$(ver)" = "$seventh" -a "$(file applied)" = "$seventh" -a -s "$T/pid" ]
run "l2. next run tries that version once more" 1
want "back again, and now put aside" [ "$(ver)" = "$seventh" -a "$(file bad)" = "$eighth" ]
rm breaks

ninth=$(release seed nine 'echo n > newfile')
run "m. a newer version" 0
want "updated" [ "$(ver)" = "$ninth" -a "$(file previous)" = "$seventh" ]
run "m2. --rollback" 0 --rollback
want "on the one before, the newer one put aside" [ "$(ver)" = "$seventh" -a "$(file applied)" = "$seventh" -a "$(file bad)" = "$ninth" ]
run "m3. next run leaves it there" 0
want "prints nothing, no restart" [ -z "$LAST_OUT" -a "$(count kicks)" = 0 -a "$(ver)" = "$seventh" ]
run "m4. --rollback with nowhere to go" 1 --rollback
want "says so" says "no version to go back to"
want "nothing touched" [ "$(ver)" = "$seventh" -a "$(count kicks)" = 0 ]

mkdir app/.git/whisper-updating; echo $$ > app/.git/whisper-updating/pid
run "n. another run is busy" 0
want "leaves at once" [ -z "$LAST_OUT" -a "$(count fetches)" = 0 -a -d app/.git/whisper-updating ]
( : ) & gone=$!; wait; echo "$gone" > app/.git/whisper-updating/pid
run "n2. a lock left by a run that was cut off" 0
want "taken over, and removed afterwards" [ "$(count fetches)" = 1 -a ! -e app/.git/whisper-updating ]

if [ -n "$OLD" ]; then
  world seed2 "$OLD"
  one=$(ver seed2)
  git clone -q "$T/seed2.git" app2 && echo "$one" > app2/.git/whisper-applied
  git clone -q "$T/seed2.git" app3 && echo "$one" > app3/.git/whisper-applied
  export APPDIR="$T/app2" RUN_APP=app2
  two=$(release seed2 two "cp '$SRC' update.sh; printf '$DEPS_FAIL' > deps.sh")
  run "o. the old updater meets the new version, whose deps.sh fails" 1
  want "left half done: new code, old mark, no restart" [ "$(ver app2)" = "$two" -a "$(file applied app2)" = "$one" -a "$(count kicks)" = 0 ]
  three=$(release seed2 three "printf '$DEPS_OK' > deps.sh")
  run "o2. the new updater finishes it" 0
  want "updated, and the old version is the one to go back to" [ "$(ver app2)" = "$three" -a "$(file applied app2)" = "$three" -a "$(file previous app2)" = "$one" ]
  export APPDIR="$T/app3" RUN_APP=app3
  run "p. the old updater installs the new version" 0
  want "updated and restarted once" [ "$(ver app3)" = "$three" -a "$(file applied app3)" = "$three" -a "$(count kicks)" = 1 ]
  run "p2. then the new updater runs" 0
  want "prints nothing, no restart" [ -z "$LAST_OUT" -a "$(count kicks)" = 0 ]
fi

echo
[ "$fails" = 0 ] && echo "ALL OK ($("$BASH" --version | head -1 | cut -c1-40), $("$REAL_GIT" --version))" || echo "$fails WRONG"
exit "$fails"

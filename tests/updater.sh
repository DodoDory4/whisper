#!/bin/bash
# Checks update.sh in a throwaway folder: fake server (a local git repo), fake launchctl,
# fake deps.sh and a fast fake sleep. Touches nothing outside its own temp folder.
# Usage: bash tests/updater.sh [/path/to/update.sh]
set -u
UPD=${1:-$(cd "$(dirname "$0")/.." && pwd)/update.sh}
SRC=$(cd "$(dirname "$UPD")" && pwd)/$(basename "$UPD")
T=$(mktemp -d /tmp/updtest.XXXXXX)
trap 'cd /; rm -rf "$T"' EXIT
cd "$T"
REAL_GIT=$(command -v git)
export HOME="$T/home" GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
mkdir -p home/Library/Logs bin

cat > bin/git <<EOF
#!/bin/bash
[ "\${1:-}" = fetch ] && echo x >> "$T/fetches"
exec "$REAL_GIT" "\$@"
EOF
cat > bin/sleep <<EOF
#!/bin/bash
echo "\$1" >> "$T/sleeps"
exec /bin/sleep "\${FAKE_SLEEP:-0.2}"
EOF
cat > bin/launchctl <<EOF
#!/bin/bash
echo "\$*" >> "$T/launchctl-calls"
[ -n "\${NO_READY:-}" ] || echo "12-25 00:00:00 ready — hold Right Option and talk" >> "$T/home/Library/Logs/whisper.log"
EOF
chmod +x bin/*
export PATH="$T/bin:$PATH"
[ "$(command -v launchctl)" = "$T/bin/launchctl" ] || { echo "launchctl is not the fake one: stop"; exit 9; }
[ "$(command -v sleep)" = "$T/bin/sleep" ] || { echo "sleep is not the fake one: stop"; exit 9; }

git init -q seed && cd seed && git config user.email t@t && git config user.name t
cp "$SRC" update.sh
printf '#!/bin/bash\necho "   (deps.sh ran)"\n' > deps.sh
git add -A && git commit -qm one && git branch -M main && cd ..
git clone -q --bare seed remote.git
git -C seed remote add origin "$T/remote.git"
git clone -q "$T/remote.git" app
git -C app rev-parse HEAD > app/.git/whisper-applied

fails=0
count() { [ -f "$T/$1" ] && wc -l < "$T/$1" | tr -d ' ' || echo 0; }
run() {  # run LABEL WANT_EXIT WANT_FETCHES [args...]
  local label=$1 want_exit=$2 want_fetches=$3; shift 3
  rm -f "$T/fetches" "$T/sleeps"
  local start=$SECONDS out code
  out=$("$BASH" app/update.sh "$@" 2>&1); code=$?
  local fetches; fetches=$(count fetches)
  local verdict=ok
  [ "$code" = "$want_exit" ] || verdict=WRONG
  case "$want_fetches" in
    "") ;;
    +*) [ "$fetches" -ge "${want_fetches#+}" ] || verdict=WRONG ;;
    *) [ "$fetches" = "$want_fetches" ] || verdict=WRONG ;;
  esac
  [ "$verdict" = ok ] || fails=$((fails + 1))
  echo "== $label: $verdict (exit $code, $fetches fetches, $(count sleeps) sleeps, $((SECONDS - start)) s)"
  [ -z "$out" ] || echo "$out" | cut -c1-150 | sed 's/^/     | /'
  LAST_OUT=$out
}
want() { # want DESCRIPTION CONDITION...
  local what=$1; shift
  if "$@"; then echo "     ok: $what"; else echo "     WRONG: $what"; fails=$((fails + 1)); fi
}
down() { mv remote.git gone.git; }
up() { mv gone.git remote.git; }
ver() { git -C app rev-parse --short HEAD; }
applied() { cut -c1-7 app/.git/whisper-applied; }
first=$(ver)

run "a. up to date, network fine" 0 1
want "prints nothing" [ -z "$LAST_OUT" ]

down; ( /bin/sleep 1; up ) &
run "b. no network at first, back after 1 s (up to date)" 0 +2
wait
want "prints nothing" [ -z "$LAST_OUT" ]

down
run "c. no network at all" 128 19
up
want "says what is wrong, once" [ "$(echo "$LAST_OUT" | grep -c "does not appear")" = 1 ]
want "waited 18 times, 10 s each" [ "$(sort -u "$T/sleeps" | tr '\n' ' ')" = "10 " -a "$(count sleeps)" = 18 ]
want "version untouched" [ "$(ver)" = "$first" -a "$(applied)" = "$first" ]

( cd seed && echo x > newfile && git add -A && git commit -qm two && git push -q origin main )
second=$(git -C seed rev-parse --short HEAD)
down; ( /bin/sleep 1; up ) &
run "d. new version, network back after 1 s" 0 +2
wait
want "now on the new version" [ "$(ver)" = "$second" -a "$(applied)" = "$second" ]
want "restarted once" [ "$(count launchctl-calls)" = 1 ]

run "e. --force when up to date" 0 1 --force
want "restarted again" [ "$(count launchctl-calls)" = 2 ]

( cd seed && echo y > newfile && git add -A && git commit -qm three && git push -q origin main )
third=$(git -C seed rev-parse HEAD)
FAKE_SLEEP=0.01 NO_READY=1 run "f. new version that does not start" 1 1
want "rolled back and marked bad" [ "$(ver)" = "$second" -a "$(applied)" = "$second" -a "$(cat app/.git/whisper-bad)" = "$third" ]
run "g. next run skips the bad version" 0 1
want "prints nothing, no restart" [ -z "$LAST_OUT" -a "$(count launchctl-calls)" = 4 ]

echo
[ "$fails" = 0 ] && echo "ALL OK ($("$BASH" --version | head -1 | cut -c1-40), $("$REAL_GIT" --version))" || echo "$fails WRONG"
exit "$fails"

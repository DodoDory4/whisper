"""The sound helper on the real Mac, with a stand-in afplay first in PATH: no sound is played."""
import sys, os, time, subprocess, tempfile, threading, shutil
from pathlib import Path
NEW = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent); sys.path.insert(0, NEW); os.chdir(NEW)
box = tempfile.mkdtemp(); played = os.path.join(box, "played")
with open(os.path.join(box, "afplay"), "w") as fh: fh.write(f'#!/bin/sh\necho "$1" >> "{played}"\n')
os.chmod(os.path.join(box, "afplay"), 0o755); os.environ["PATH"] = box + os.pathsep + os.environ["PATH"]
assert shutil.which("afplay") == os.path.join(box, "afplay"), "stand-in afplay is not first: stop"
import whisper as W
W.log = lambda m: print("    log:", m)
ok = True
def check(name, cond, info=""):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info, flush=True)
def played_now(wait=0.5):
    time.sleep(wait)
    return sorted(open(played).read().split("\n")[:-1]) if os.path.exists(played) else []
def kids(pid): return subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
on, off = {"ui": {"sounds": True}}, {"ui": {"sounds": False}}
print("sh is:", os.path.realpath("/bin/sh"), subprocess.run(["/bin/sh", "--version"], capture_output=True, text=True).stdout.split("\n")[0][:60])
W.play(off, "/x/Tink.aiff"); W.play(off, "")
check("sounds off: nothing played, no helper", W._player is None and played_now(0.1) == [])
W.play(on, ""); helper = W._player
check("helper waits, nothing played yet", helper is not None and helper.poll() is None and played_now(0.2) == [])
W.play(on, "/x/Tink.aiff"); W.play(on, "/x/My Pop.aiff")
check("played by the same helper, names with spaces too", played_now() == ["/x/My Pop.aiff", "/x/Tink.aiff"] and W._player is helper, played_now(0))
for _ in range(200): W.play(on, "/x/Tink.aiff"); time.sleep(0.005)
check("200 in a row all played, nothing left hanging", len(played_now(1.5)) == 202 and kids(helper.pid) == [], (len(played_now(0)), len(kids(helper.pid))))
zombies = subprocess.run("ps -axo stat=,ppid= | awk '$1 ~ /Z/ {print $2}' | grep -c -x %d" % helper.pid, shell=True, capture_output=True, text=True).stdout.strip()
check("no dead leftovers under the helper", zombies == "0", zombies)

def blocked(label, fn, n=40):  # how long does asking for a sound hold up another thread (stand-in for the audio thread)?
    worst_gaps, calls = [], []
    for _ in range(n):
        gaps, stop = [], threading.Event()
        def ticker():
            last = time.perf_counter()
            while not stop.is_set():
                time.sleep(0.0005); now = time.perf_counter(); gaps.append(now - last); last = now
        t = threading.Thread(target=ticker, daemon=True); t.start(); time.sleep(0.03)
        del gaps[:]; a = time.perf_counter(); p = fn(); calls.append(time.perf_counter() - a)
        time.sleep(0.03); stop.set(); t.join(); worst_gaps.append(max(gaps))
        if p is not None: p.wait()
    worst_gaps.sort(); calls.sort()
    print(f"    {label}: the call takes {calls[n // 2] * 1000:.2f} ms (worst {calls[-1] * 1000:.2f}); another thread held up {worst_gaps[n // 2] * 1000:.1f} ms typically, {worst_gaps[-1] * 1000:.1f} ms worst")
    return worst_gaps[n // 2], calls[n // 2]
old_gap, old_call = blocked("old way (start afplay ourselves)", lambda: subprocess.Popen(["afplay", "/x/a"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
new_gap, new_call = blocked("new way (ask the waiting helper)", lambda: W.play(on, "/x/a"))
idle_gap, _ = blocked("doing nothing (for comparison)", lambda: None)
check("asking the helper costs next to nothing", new_call < 0.0005 and new_gap <= idle_gap + 0.0015, f"{new_call * 1000:.3f} ms")
helper.kill(); helper.wait(); W.play(on, "/x/Funk.aiff")
check("helper gone -> a new one, sound still played", W._player is not helper and W._player.poll() is None and played_now().count("/x/Funk.aiff") == 1)
last = W._player; last.stdin.close()
try: last.wait(timeout=3)
except Exception: pass
check("helper ends when Whisper does", last.poll() is not None)
shutil.rmtree(box, ignore_errors=True)
print("ALL OK" if ok else "SOMETHING FAILED")

"""A grammar fixer left behind by an earlier run is stopped at the next start; nothing else is touched.
Uses stand-in programs named llama-server that only sleep. usage: leftover.py CODE_DIR"""
import sys, os, time, subprocess, tempfile, shutil
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import cleanup as C
box = tempfile.mkdtemp(); model = os.path.join(box, "my model.gguf"); other = os.path.join(box, "other.gguf")
open(model, "w").close(); open(other, "w").close()
fake = os.path.join(box, "llama-server")
with open(fake, "w") as fh: fh.write("#!/bin/sh\ntrap 'kill $c; exit' TERM\nsleep 120 >/dev/null 2>&1 & c=$!\nwait\n")
os.chmod(fake, 0o755)
def alive(pid):
    try: os.kill(pid, 0)
    except OSError: return False
    return "Z" not in subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
def orphan(*args):   # started by a parent that is gone at once: it now belongs to process 1
    out = subprocess.run(["/bin/sh", "-c", '"$@" >/dev/null 2>&1 & echo $!', "sh", fake, *args], capture_output=True, text=True).stdout
    return int(out.strip())
ours_orphan = orphan("-m", model, "--port", "1")
other_orphan = orphan("-m", other, "--port", "2")
ours_child = subprocess.Popen([fake, "-m", model, "--port", "3"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)          # a running Whisper's own fixer
time.sleep(0.5)
ppid = lambda pid: subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
print("parents: left-behind", ppid(ours_orphan), "| other model", ppid(other_orphan), "| own child", ppid(ours_child.pid), "(me:", os.getpid(), ")")
logs = []
cleaner = C.Cleaner(C.Path(model), logs.append)
t0 = time.perf_counter(); cleaner._stop_leftovers(); took = time.perf_counter() - t0
time.sleep(0.5)
ok = True
def check(name, cond, info=""):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info)
if ppid(other_orphan) == "1":
    check("left-behind fixer with our model: stopped", not alive(ours_orphan), logs)
    check("it is written down once", len(logs) == 1 and "left behind" in logs[0], logs)
else:
    print("NOTE: here a parentless process does not go to process 1, so nothing can be told apart; only the leave-alone checks count")
    check("nothing stopped", alive(ours_orphan) and not logs, logs)
check("fixer with another model: left alone", alive(other_orphan))
check("fixer that still has its Whisper: left alone", alive(ours_child.pid))
check("takes a moment only", took < 0.5, f"{took * 1000:.0f} ms")
for pid in (ours_orphan, other_orphan, ours_child.pid):
    try: os.kill(pid, 15)
    except OSError: pass
ours_child.wait(); shutil.rmtree(box, ignore_errors=True)
print("ALL OK" if ok else "SOMETHING FAILED")

"""Live-path smoke test on the real Mac, without touching the microphone, the keyboard or the screen.
Real key-event objects go into the app's own handler, its real worker and processor threads run, and
Parakeet hears computer-made speech (say -o) fed through the recorder's callback by a stand-in stream.
Typing, sounds, notifications and the pill are replaced by prints.   usage: .venv/bin/python tests/mac_live.py [CODE_DIR]"""
import sys, os, time, subprocess, threading, wave, uuid
from pathlib import Path
NEW = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent); sys.path.insert(0, NEW); os.chdir(NEW)
import numpy as np
import Quartz
import tempfile
import store
store.DATA_DIR = Path(tempfile.mkdtemp())  # this test's dictations never reach the real history or numbers
import whisper as W

out = []
def note(*a):
    line = " ".join(str(x) for x in a); out.append(line); print(line, flush=True)
W.log = lambda m: note("    log:", m[:170])
W.play = lambda cfg, snd: note("    <sound", snd.split("/")[-1] + ">")
W.notify = lambda *a, **k: note("    <notification:", a[0] + ">")
W.open_settings = lambda *a, **k: note("    <would open settings>")
W.keep_clip = lambda *a, **k: None
W.STATE_PATH = Path(tempfile.mkdtemp()) / "state.json"
W.CLIPS_DIR = Path(tempfile.mkdtemp())
W.scrub_old_text = lambda: None                    # the real log is none of this test's business
typed = []
slow_typing = [0.0]; upset = [False]   # upset: our own typing makes the system report the key as up
def fake_paste(text, cfg):
    if slow_typing[0]:
        upset[0] = True; time.sleep(slow_typing[0]); upset[0] = False
    typed.append(text); note("    TYPED:", text[:230])
W.paste_text = fake_paste
W.can_type = lambda: True

SR = 16000
def tts(text, rate=190):
    path = f"/tmp/live_{uuid.uuid4().hex}.wav"
    subprocess.run(["say", "-r", str(rate), "-o", path, "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    os.unlink(path)
    return a

class Stream:
    """Stands in for the microphone stream: calls the recorder's callback in real time."""
    def __init__(self, callback, samplerate, **kw):
        self.cb, self.rate, self.stopped = callback, int(samplerate), False
        self.stop_takes = Stream.plan.get("stop_takes", 0)   # macOS stalling the stop
    def start(self):
        threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        plan = Stream.plan
        if plan["dead"]:
            return
        time.sleep(plan["opens_after"])
        audio = np.zeros(0, np.float32)
        if plan["audio"] is not None:  # the speaker starts 0.3 s after the microphone is on
            audio = np.concatenate((np.zeros(int(0.3 * self.rate), np.float32), np.repeat(plan["audio"], self.rate // SR)))
        rng = np.random.default_rng(1); sent = 0; t0 = time.monotonic()
        while not self.stopped:
            want = int((time.monotonic() - t0) * self.rate)
            if want > sent:
                block = audio[sent:want] if sent < audio.size else np.zeros(0, np.float32)
                if block.size < want - sent:
                    block = np.concatenate((block, np.zeros(want - sent - block.size, np.float32)))
                block = (block + rng.normal(0, 0.0008, block.size)).astype(np.float32)
                self.cb(block.reshape(-1, 1), block.size, None, None)
                sent = want
            time.sleep(0.01)
    def stop(self): self.stopped = True; time.sleep(self.stop_takes)
    def close(self): pass
Stream.plan = {"dead": False, "opens_after": 0.2, "audio": None}
W.sd.InputStream = Stream
W.sd.query_devices = lambda kind=None: {"name": "stand-in microphone"}
W.sd._terminate = lambda: note("    <audio system reset>")
W.sd._initialize = lambda: None

flashed = []
class Pill:
    def __init__(self): self.tag = ""
    def set(self, mode): note("    pill:", mode)
    def flash(self, mode, seconds, **info): flashed.append(time.monotonic()); note("    pill flash:", mode, info if "words" in info else "")

cfg = W.merge(W.load_config(), {"ui": {"sounds": True, "notifications": True}, "output": {"paste": True}})
app = W.WhisperApp(cfg); app.trigger = "right_option"; app.hud = Pill(); app.cleaner = None
app.engines.start()
app.engines.scribe = None   # nothing leaves this Mac in this test
note("engine ready; word times:", app.engines.parakeet._has_times)
held = [False]
app._trigger_held = lambda: held[0] and not upset[0]
app._restart = lambda why: note("    !! would restart:", why)
app.thread.start(); app.processor.start()
threading.Thread(target=app._watchdog, daemon=True).start()

def trigger(down):
    ev = Quartz.CGEventCreateKeyboardEvent(None, 61, down)
    Quartz.CGEventSetType(ev, Quartz.kCGEventFlagsChanged)
    Quartz.CGEventSetFlags(ev, Quartz.kCGEventFlagMaskAlternate if down else 0)
    held[0] = down
    app._handle(Quartz.kCGEventFlagsChanged, ev)
def other_key():
    app._handle(Quartz.kCGEventKeyDown, Quartz.CGEventCreateKeyboardEvent(None, 0, True))
def settle(limit=30.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        time.sleep(0.1)
        if app.commands.empty() and app.jobs.unfinished_tasks == 0 and app.state == W.IDLE and not app._starting:
            time.sleep(0.3); return
    note("    !! did not settle")
results = []
def scene(name, expect, body):
    note(f"\n== {name}")
    typed.clear(); mark = len(out)
    body(); settle()
    seen = out[mark:]
    ok = expect(seen)
    results.append((name, ok)); note("   ", "OK" if ok else "!! NOT AS EXPECTED")
has = lambda seen, word: any(word in l for l in seen)

short = tts("Please open the settings and turn the volume down a little.")
one = tts("Okay.")
para = "This is the first sentence of a longer dictation. [[slnc 700]] It keeps going for a while so that the background transcription has something to do. [[slnc 700]] "
long_take = tts(para * 4 + "And this is the very last sentence of the long take.")
note(f"test speech: short {short.size / SR:.1f}s, one word {one.size / SR:.1f}s, long {long_take.size / SR:.1f}s")

def normal():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short}
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
scene("normal take", lambda s: has(s, "pill: starting") and has(s, "pill: listening") and has(s, "Tink") and len(typed) == 1 and "volume" in typed[0].lower()
      and has(s, "pill flash: done {'words': 11}") and not has(s, "flash: missed"), normal)

def word():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": one}
    trigger(True); time.sleep(0.5 + one.size / SR + 0.3); trigger(False)
scene("one-word take", lambda s: len(typed) == 1 and "ok" in typed[0].lower(), word)

def brush():
    Stream.plan = {"dead": False, "opens_after": 0.3, "audio": short}
    trigger(True); time.sleep(0.08); trigger(False)
scene("brush of the key", lambda s: not typed and not has(s, "listening") and not has(s, "<sound") and not has(s, "flash"), brush)

def shortcut():
    Stream.plan = {"dead": False, "opens_after": 0.3, "audio": short}
    trigger(True); time.sleep(0.1); other_key(); time.sleep(0.1); trigger(False)
scene("Option plus another key (shortcut)", lambda s: not typed and not has(s, "listening") and not has(s, "<sound") and not has(s, "flash"), shortcut)

def cancel_mid():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short}
    trigger(True); time.sleep(1.6); other_key(); time.sleep(0.3); trigger(False)
scene("another key 1.6 s into a take (cancel)", lambda s: not typed and has(s, "cancelled") and has(s, "Funk") and has(s, "flash: missed"), cancel_mid)

def dead():
    Stream.plan = {"dead": True, "opens_after": 0, "audio": None}
    trigger(True); time.sleep(2.6); trigger(False)
scene("microphone that sends nothing", lambda s: not typed and not has(s, "pill: listening") and not has(s, "Tink") and has(s, "no sound") and has(s, "Funk") and has(s, "flash: missed"), dead)
scene("normal take right after (audio system reset first)", lambda s: len(typed) == 1 and has(s, "audio system reset"), normal)

def silent():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": None}
    trigger(True); time.sleep(1.8); trigger(False)
scene("held without speaking", lambda s: not typed and has(s, "flash: missed") and not has(s, "Funk"), silent)

def back_to_back():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short}
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
    time.sleep(0.05)
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
scene("two takes back to back", lambda s: len(typed) == 2, back_to_back)

def typing_overlap():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short}
    slow_typing[0] = 1.5
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
    end = time.monotonic() + 3
    while not upset[0] and time.monotonic() < end: time.sleep(0.01)
    slow_typing[0] = 0.0                       # take 1 is being typed now, slowly; take 2 starts during it
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
scene("next take started while the last one is still being typed", lambda s: len(typed) == 2 and "little" in typed[1].lower() and not has(s, "watchdog"), typing_overlap)

def slow_mic():
    Stream.plan = {"dead": True, "opens_after": 0, "audio": None}
    trigger(True); time.sleep(1.4); trigger(False)
scene("1.4 s press, microphone not on yet", lambda s: not typed and has(s, "before the microphone was on") and has(s, "Funk") and has(s, "flash: missed") and not has(s, "no sound in"), slow_mic)

def long_one():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": long_take}
    trigger(True); time.sleep(0.5 + long_take.size / SR + 0.4); trigger(False)
scene(f"long take ({long_take.size / SR:.0f}s, background chunks)", lambda s: len(typed) == 1 and "very last sentence" in typed[0].lower() and typed[0].lower().count("first sentence") == 4, long_one)

def stalled():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short, "stop_takes": 5.4}
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
    time.sleep(2.0)                              # pressed again 2 s later, like on 25 Dec, and held
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short}
    t0 = time.monotonic(); trigger(True)
    while not any("pill: listening" in l for l in out[-6:]) and time.monotonic() - t0 < 8: time.sleep(0.02)
    note(f"    (second take's microphone on {time.monotonic() - t0:.1f}s after the press)")
    time.sleep(0.3 + short.size / SR + 0.4); trigger(False)
scene("macOS stalls the microphone's stop for 5.4 s, next press 2 s later",
      lambda s: len(typed) == 2 and "volume" in typed[1].lower() and not has(s, "would restart") and has(s, "took 5.") and has(s, "s to close"), stalled)
scene("normal take after that", lambda s: len(typed) == 1 and not has(s, "would restart") and not has(s, "to close"), normal)

def stalled_keys():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short, "stop_takes": 5.4}
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)       # take 1: its stop stalls for 5.4 s
    time.sleep(0.6)
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short}
    trigger(True); time.sleep(0.12); trigger(False)                               # a brush of the key
    time.sleep(0.4)
    trigger(True); time.sleep(0.1); other_key(); time.sleep(0.1); trigger(False)  # Option plus a key
    time.sleep(0.4)
    trigger(True); time.sleep(1.5); trigger(False); let_go = time.monotonic()     # held 1.5 s, then let go
    time.sleep(0.4)
    note(f"    (told {flashed[-1] - let_go:.2f}s after letting go)" if flashed and flashed[-1] > let_go - 0.1 else "    (!! not told after letting go)")
    time.sleep(2.8)                                                               # by now the stall is over
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
scene("keys during a stalled stop: brush, shortcut, 1.5 s press let go, then a normal take",
      lambda s: len(typed) == 2 and not has(s, "would restart") and sum("flash: missed" in l for l in s) == 1 and sum("Funk" in l for l in s) == 1
      and has(s, "before the microphone was on") and any("(told 0." in l for l in s) and has(s, "s to close"), stalled_keys)

def stuck():
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short, "stop_takes": 600}
    trigger(True); time.sleep(0.5 + short.size / SR + 0.4); trigger(False)
    time.sleep(1.0); t0 = time.monotonic()
    Stream.plan = {"dead": False, "opens_after": 0.2, "audio": short}
    trigger(True)
    while not any("would restart" in l for l in out[-4:]) and time.monotonic() - t0 < 9: time.sleep(0.02)
    note(f"    (gave up {time.monotonic() - t0:.1f}s after the second press)")
    trigger(False)
scene("microphone that never closes (last: Whisper would restart here)",
      lambda s: len(typed) == 1 and has(s, "would restart: The microphone got stuck") and has(s, "still not closed"), stuck)

note("\nSUMMARY:", ", ".join(f"{n}: {'ok' if ok else 'NOT OK'}" for n, ok in results))
note("ALL OK" if all(ok for _, ok in results) else "SOMETHING IS NOT AS EXPECTED")
app.engines.stop()
os._exit(0)

"""The real main loop, island and menu on a Mac, with nothing to see or hear: the island's panel is
placed far outside the screen, the menu bar gets no icon, no key is listened to, the microphone is
a stand-in, the speech engine a fake and the clipboard a private one.   usage: .venv/bin/python tests/mac_ui.py [CODE_DIR] [terminate]"""
import sys, os, time, threading, signal, subprocess, wave, uuid, tempfile
from pathlib import Path
NEW = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent); sys.path.insert(0, NEW); os.chdir(NEW)
TERMINATE = "terminate" in sys.argv[2:]
import numpy as np
import store
store.DATA_DIR = Path(tempfile.mkdtemp())  # this test's dictations never reach the real history or numbers
import AppKit, Quartz
import whisper as W
import hud

lines = []
def note(*a):
    line = " ".join(str(x) for x in a); lines.append(line); print(line, flush=True)
W.log = lambda m: note("    log:", m[:170])
W.play = lambda cfg, snd: None
W.notify = lambda *a, **k: note("    <notification:", a[0] + ">")
W.open_settings = lambda *a, **k: note("    <would open settings>")
W.keep_clip = lambda *a, **k: None
W.STATE_PATH = Path(tempfile.mkdtemp()) / "state.json"
W.CLIPS_DIR = Path(tempfile.mkdtemp())             # "clear recent dictations" clears only this
W.scrub_old_text = lambda: None                    # the real log is none of this test's business
W.acquire_lock = lambda: None                      # the real Whisper keeps its own lock
W.ensure_microphone_access = lambda: None
W.Quartz.CGPreflightListenEventAccess = lambda: True
W.Quartz.CGRequestListenEventAccess = lambda: None  # never ask macOS for anything from here
typed = []
W.paste_text = lambda text, cfg: typed.append(text)
W.can_type = lambda: True

class _Button:
    def setImage_(self, i): pass
    def setTitle_(self, t): pass
    def performClick_(self, s): opened.append(1)
class _Item:
    def button(self): return _Button()
    def setMenu_(self, m): pass
class _Bar:
    @staticmethod
    def systemStatusBar():
        return type("B", (), {"statusItemWithLength_": lambda self, n: _Item()})()
private_board = AppKit.NSPasteboard.pasteboardWithUniqueName()   # the real clipboard is never touched
class _Boards:
    generalPasteboard = staticmethod(lambda: private_board)
class _Kit:  # AppKit, but without an icon in the menu bar and with a clipboard of its own
    def __getattr__(self, name):
        return _Bar if name == "NSStatusBar" else _Boards if name == "NSPasteboard" else getattr(AppKit, name)
hud.AppKit = _Kit()
opened = []
real_make = hud.Island._make_panel
def far_away(self):
    real_make(self)
    if self.panel is not None:
        self.panel.setFrameOrigin_((-6000, -6000))   # before it is first drawn: never seen
hud.Island._make_panel = far_away

SR = 16000
def tts(text):
    path = f"/tmp/ui_{uuid.uuid4().hex}.wav"
    subprocess.run(["say", "-o", path, "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    os.unlink(path)
    return a
speech = tts("Please open the settings and turn the volume down a little.")

class Stream:
    """Stands in for the microphone: calls the recorder's callback in real time."""
    def __init__(self, callback, samplerate, **kw): self.cb, self.rate, self.stopped = callback, int(samplerate), False
    def start(self): threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        time.sleep(0.2)
        audio = np.concatenate((np.zeros(int(0.3 * self.rate), np.float32), np.repeat(speech, self.rate // SR)))
        rng = np.random.default_rng(1); sent = 0; t0 = time.monotonic()
        while not self.stopped:
            want = int((time.monotonic() - t0) * self.rate)
            if want > sent:
                block = audio[sent:want] if sent < audio.size else np.zeros(0, np.float32)
                if block.size < want - sent:
                    block = np.concatenate((block, np.zeros(want - sent - block.size, np.float32)))
                block = (block + rng.normal(0, 0.0008, block.size)).astype(np.float32)
                self.cb(block.reshape(-1, 1), block.size, None, None); sent = want
            time.sleep(0.01)
    def stop(self): self.stopped = True
    def close(self): pass
W.sd.InputStream = Stream

cfg = W.merge(W.load_config(), {"ui": {"sounds": False, "notifications": False}, "output": {"paste": True},
                                "cleanup": {"enabled": False}, "model": {"live_chunking": False}})
app = W.WhisperApp(cfg)
app._start_tap = lambda: True            # no key is listened to here
app.engines.start = lambda: time.sleep(1.0)   # "loading", so a take can be spoken meanwhile
app.engines.listen = lambda audio, lang, **k: time.sleep(0.4) or ("Hello there, this is a test.", True)
app.engines.warm_for = lambda lang=None: None
app.engines.stop = lambda: note("    <engines stopped>")
app._init_cleaner = lambda: None
held = [False]
app._trigger_held = lambda: held[0]
app._restart = lambda why: note("    !! would restart:", why)
real_cleanup = app._cleanup
def cleanup():
    real_cleanup(); note("    <cleanup ran>")
    if TERMINATE:
        report()
app._cleanup = cleanup

def trigger(down):
    ev = Quartz.CGEventCreateKeyboardEvent(None, 61, down)
    Quartz.CGEventSetType(ev, Quartz.kCGEventFlagsChanged)
    Quartz.CGEventSetFlags(ev, Quartz.kCGEventFlagMaskAlternate if down else 0)
    held[0] = down
    app._handle(Quartz.kCGEventFlagsChanged, ev)
def on_main(fn):
    done, box = threading.Event(), {}
    def run():
        try: box["v"] = fn()
        except Exception as exc: box["v"] = f"ERROR {exc!r}"
        done.set()
    hud.on_main(run)
    return box.get("v") if done.wait(5) else "NO ANSWER FROM THE MAIN THREAD"
results = []
def check(name, cond, info=""):
    results.append((name, bool(cond))); note(("OK   " if cond else "!!   ") + name, info if not cond else "")
def modes_during(seconds, step=0.02):
    seen = []; end = time.monotonic() + seconds
    while time.monotonic() < end:
        m = app.hud._mode if app.hud.panel is not None else "hidden"
        if not seen or seen[-1] != m: seen.append(m)
        time.sleep(step)
    return seen
def settle(limit=20.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        time.sleep(0.05)
        if app.commands.empty() and app.jobs.unfinished_tasks == 0 and app.state == W.IDLE and not app._starting: return True
    return False

def scenario():
    try:
        time.sleep(0.3)
        check("main loop runs and answers", on_main(lambda: 42) == 42)
        check("menu and island are there while the engine still loads", app.menu is not None and app.hud is not None and app._loading, (app.menu, app.hud, app._loading))
        check("health says so", app.health() == (False, "Starting up…"), app.health())
        # a take spoken while the engine is still loading: it waits in line and is typed after
        watcher = {}; t = threading.Thread(target=lambda: watcher.update(seen=modes_during(6.0))); t.start()
        trigger(True); time.sleep(0.5 + speech.size / SR + 0.3); trigger(False)
        ok = settle(); t.join()
        check("take during loading: typed once the engine is ready", ok and typed == ["Hello there, this is a test."], (ok, typed))
        seen = watcher["seen"]
        order = [m for m in seen if m != "hidden"]
        check("island: starting, listening, working, done, then gone", order[:4] == ["starting", "listening", "working", "done"] and seen[-1] == "hidden", seen)
        check("ready line logged", any("ready — hold Right Option and talk" in l for l in lines) and not app._loading)
        check("history has it, the log does not", app.recent()[0]["text"] == "Hello there, this is a test." and not any("Hello there" in l for l in lines))
        st = on_main(lambda: (app.hud.panel is None, app.hud.timer is None))
        check("island: panel and timer are dropped when it is gone", st == (True, True), st)
        # a message with a button
        app.menu = app.menu; app.recorder.device = "Test Microphone"; app._dead_mic(2.0); time.sleep(0.6)
        st = on_main(lambda: (app.hud._mode, round(app.hud._row2, 1), bool(app.hud.panel.ignoresMouseEvents())))
        check("island: dead microphone message is open and clickable", st == ("missed", 1.0, False), st)
        on_main(lambda: app.hud.view.mouseUp_(None)); time.sleep(0.2)
        check("island: a click on it opens the menu", opened == [1], opened)
        app.hud.set("working"); time.sleep(0.2)   # the next take is being worked on: the message must stay
        check("island: a message in words outlasts 'working'", app.hud._mode == "missed", app.hud._mode)
        app.hud.set("listening"); time.sleep(0.2)
        check("island: a new take replaces it", app.hud._mode == "listening", app.hud._mode)
        app.hud.set(None); time.sleep(0.6)
        check("island: gone again after the message", on_main(lambda: app.hud.panel is None) is True)
        screens = hud.Island._screen; hud.Island._screen = lambda self: None   # lid closed: no screen at all
        app.hud.set("working"); time.sleep(0.3); app.hud.set(None); time.sleep(0.2)
        hud.Island._screen = screens
        check("island: no screen is no error", not app.hud._complained and on_main(lambda: app.hud.panel is None) is True)
        # the menu, built from the real app
        app.history.add("Can you send me the invoice before Friday? I'd like to check the numbers first.", app="Mail", language="en")
        n = on_main(lambda: (app.menu._rebuild(), app.menu.menu.numberOfItems())[1])
        check("menu: builds from the real app", isinstance(n, int) and n >= 10, n)
        names, chosen, default = app.microphones()
        check("menu: microphones listed", len(names) >= 1 and default in names and chosen == "", (len(names), chosen))
        os.makedirs("/tmp/whpics", exist_ok=True)
        r = on_main(lambda: hud.menu_picture(app.menu, "/tmp/whpics/30-live-menu.png", lit_row=0))
        check("menu: picture of the live menu", r is None and os.path.exists("/tmp/whpics/30-live-menu.png"), r)
        on_main(lambda: app.menu._rebuild())
        rows = [("", "", "")] + [(nm, nm, "") for nm in names]
        on_main(lambda: app.menu._click_controls(None, 300, 8 + len(rows) * 28 + 4 + 20, rows))
        check("menu: a click on NL switches the language", app.language == "nl" and W.load_state().get("language") == "nl" and app.hud.tag == "NL", app.language)
        app.set_language("auto")
        entry = app.recent()[0]; typed.clear()
        on_main(lambda: app.menu._click_recent(None, 100, entry)); time.sleep(0.6); settle()
        check("menu: a click on a dictation types it again", typed == [entry["text"]], typed)
        on_main(lambda: app.menu._click_recent(None, hud.MENU_W - 20 - 29 - 5 - 15, entry))
        board = on_main(lambda: str(private_board.stringForType_(AppKit.NSPasteboardTypeString)))
        check("menu: a click on the copy button copies it", board == entry["text"], "(not the same)")
        # the watchdog asks the main thread to answer
        p0 = app._pong_at; time.sleep(W.WATCHDOG_IDLE_S + 1.5)
        check("watchdog: the main thread answers its question", app._pong_at > p0 and not any("would restart" in l for l in lines), (p0, app._pong_at))
        if TERMINATE:
            note("-- macOS ends the app (as when logging out)")
            hud.on_main(lambda: AppKit.NSApp.terminate_(None))
        else:
            note("-- kill (SIGTERM)")
            os.kill(os.getpid(), signal.SIGTERM)
    except Exception as exc:
        import traceback; traceback.print_exc()
        check("scenario ran to its end", False, repr(exc)); report(); os._exit(1)

def report():
    note("\nSUMMARY:", ", ".join(f"{n}: {'ok' if ok else 'NOT OK'}" for n, ok in results))
    note("ALL OK" if all(ok for _, ok in results) else "SOMETHING IS NOT AS EXPECTED")

threading.Thread(target=scenario, daemon=True).start()
threading.Timer(90, lambda: (note("!! timed out"), report(), os._exit(2))).start()
t0 = time.monotonic()
app.run()
check("kill: the main loop ended and everything was tidied", app._cleaned and any("bye" in l for l in lines) and any("cleanup ran" in l for l in lines))
report()
os._exit(0)

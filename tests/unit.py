"""Checks of the logic with fake engines and fake macOS modules: runs anywhere, no Mac needed.

    python tests/unit.py            (needs numpy)
"""
import sys, time, threading
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "stubs")); sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent))
import numpy as np
import tempfile
import store
store.DATA_DIR = Path(tempfile.mkdtemp())  # history and numbers of these checks never touch the real ones
import whisper as W
SR = 16000
logs = []
W.log = lambda m: logs.append(m)
real_play, real_notify, real_open_settings = W.play, W.notify, W.open_settings
W.play = lambda cfg, snd: logs.append(f"<sound {snd.split('/')[-1]}>")
W.notify = lambda *a, **k: logs.append(f"<notify {a[0]}>")
W.open_settings = lambda pane: logs.append(f"<settings {pane}>")
W.keep_clip = lambda *a, **k: None
rng = np.random.default_rng(0)
def noise(s, lvl=0.001): return rng.normal(0, lvl, int(s * SR)).astype(np.float32)
def voice(s, lvl=0.08):
    t = np.arange(int(s * SR)) / SR
    return (lvl * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)
ok = True
def check(name, cond, info=""):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info)

# 1. padding
a = np.concatenate((noise(0.3), voice(1.0), noise(0.3)))
p = W.pad_with_noise(a, 0.5, 0.5)
check("pad length", p.size == a.size + SR, p.size)
check("pad deterministic", np.array_equal(p, W.pad_with_noise(a, 0.5, 0.5)))
check("pad level near floor", 0.0005 < float(np.sqrt(np.mean(p[:4000] ** 2))) < 0.003, float(np.sqrt(np.mean(p[:4000] ** 2))))
check("pad keeps input", np.array_equal(a, np.concatenate((noise(0), a))) and a.dtype == np.float32)
check("tiny audio ok", W.pad_with_noise(np.zeros(10, np.float32), 0.5, 0.5).size == 10 + SR)

# 2. unheard speech
check("silence -> 0", W.unheard_speech(noise(2.0)) == 0.0, W.unheard_speech(noise(2.0)))
u = W.unheard_speech(a)
check("voice run ~1s", 0.9 <= u <= 1.1, u)
check("covered -> 0", W.unheard_speech(a, [(0.8, 0.9), (1.2, 1.4), (1.6, 1.75)], offset=0.5) < 0.1,
      W.unheard_speech(a, [(0.8, 0.9), (1.2, 1.4), (1.6, 1.75)], offset=0.5))
two = np.concatenate((noise(0.3), voice(1.0), noise(0.6), voice(1.2), noise(0.3)))
u2 = W.unheard_speech(two, [(0.9, 1.0), (1.3, 1.7)], offset=0.5)   # only the first part got words
check("second part unheard ~1.2s", 1.0 <= u2 <= 1.3, u2)
click = np.concatenate((noise(1.0), voice(0.04, 0.3), noise(1.0)))
check("click is not speech", W.unheard_speech(click) < W.MISS_EMPTY_S, W.unheard_speech(click))
steady = noise(3.0, 0.05)
check("steady loud noise is not speech", W.unheard_speech(steady) < W.MISS_EMPTY_S, W.unheard_speech(steady))

# 2b. takes that are speech from edge to edge (normalised, no silence at all)
def syllables(s, lvl=0.25, seed=3):
    r = np.random.default_rng(seed); out = []; n = 0
    while n < s * SR:
        d = int(r.uniform(0.09, 0.2) * SR); t = np.arange(d) / SR
        env = np.sin(np.pi * np.arange(d) / d) ** 0.5
        out.append((lvl * r.uniform(0.5, 1.0) * env * np.sin(2 * np.pi * r.uniform(120, 220) * t)).astype(np.float32))
        c = int(r.uniform(0.03, 0.08) * SR); out.append((lvl * 0.06 * r.normal(0, 1, c)).astype(np.float32)); n += d + c
    return W.normalize_audio(np.concatenate(out)[: int(s * SR)])
for dur in (0.6, 1.0, 2.0, 25.0):
    d = syllables(dur)
    u = W.unheard_speech(d)
    check(f"edge-to-edge speech {dur}s is heard as voice", u >= 0.4, round(u, 2))
    pad = W.pad_with_noise(d, 0.5, 0.5)[:8000]
    lvl = float(np.sqrt(np.mean(pad ** 2))); sp = float(np.percentile(W.frame_rms(d), 95))
    check(f"edge-to-edge speech {dur}s gets soft padding", lvl <= 0.031 * sp, (round(lvl, 4), round(sp, 3)))
hum = W.normalize_audio(noise(3.0, 0.02))
check("normalised steady hum is still not voice", W.unheard_speech(hum) < W.MISS_EMPTY_S, W.unheard_speech(hum))
noisy = np.concatenate((noise(0.5, 0.05), syllables(1.5) , noise(0.5, 0.05))); noisy[8000:8000 + 24000] += noise(1.5, 0.05)
un = W.unheard_speech(W.normalize_audio(noisy))
check("speech in a noisy room: voice found, noise not counted", 0.5 <= un <= 1.7, round(un, 2))

# 3. Engines.listen with a fake Parakeet
class FakeParakeet:
    def __init__(self, script): self.script = list(script); self.calls = 0
    def transcribe_timed(self, audio):
        self.calls += 1
        return self.script.pop(0) if self.script else ("", [])
cfg = W.merge(W.DEFAULTS, {})
def engines(script, whisper_text=None):
    e = W.Engines(cfg); e.parakeet = FakeParakeet(script)
    class FW:
        def available(self): return whisper_text is not None
        def transcribe_samples(self, s, l): return whisper_text
        def stop_server(self): pass
    e.whisper = FW(); return e
full = [(0.8, 1.0), (1.1, 1.5), (1.55, 1.75)]
class Spy(FakeParakeet):
    def transcribe_timed(self, audio): self.heard = getattr(self, "heard", []) + [audio]; return super().transcribe_timed(audio)
e = W.Engines(cfg); e.parakeet = Spy([("Hello there.", [(0.3, 0.5), (0.6, 1.0), (1.05, 1.25)])])
r = e.listen(a)
check("first pass hears the take exactly as it is (same as before this change)", r == ("Hello there.", True) and len(e.parakeet.heard) == 1 and e.parakeet.heard[0] is a, r)
e = W.Engines(cfg); e.parakeet = Spy([("", []), ("Hello there.", full)]); r = e.listen(a)
check("second pass has noise around it", r == ("Hello there.", True) and e.parakeet.heard[1].size == a.size + SR, r)
check("prepare_audio trims as before", W.prepare_audio(a).size == a.size - int(0.04 * SR) - int(0.05 * SR))
e = engines([("Hello there.", full)])
check("complete first pass", e.listen(a) == ("Hello there.", True) and e.parakeet.calls == 1, e.parakeet.calls)
e = engines([("", []), ("Hello there.", [(1.3, 1.5), (1.6, 2.0), (2.05, 2.25)])])
check("empty then rescued by retry", e.listen(a) == ("Hello there.", True) and e.parakeet.calls == 2, (e.parakeet.calls, logs[-1]))
e = engines([("", []), ("", []), ("", [])])
check("empty every time, no rescue allowed", e.listen(a, rescue=False) == ("", False) and e.parakeet.calls == len(W.PAD_LADDER), e.parakeet.calls)
e = engines([("", []), ("", []), ("", [])], whisper_text="Hello from Whisper.")
check("empty x3 -> local Whisper", e.listen(a) == ("Hello from Whisper.", True), logs[-1])
e = engines([("", []), ("", []), ("", [])])
check("empty x3, no other engine", e.listen(a) == ("", False))
e = engines([("", []), ("", []), ("", [])], whisper_text="Thanks for watching.")
check("rescue engine answers with a stock phrase -> still counts as speech lost", e.listen(a) == ("", False), e.listen(a))
e = engines([("", []), ("", []), ("", [])])
check("silence: one decode, nothing to hear, no alarm", e.listen(noise(2.0) * 50) == ("", True) and e.parakeet.calls == 1, e.parakeet.calls)
tinked = noise(2.0) * 5; tinked[2400:3040] += voice(0.04, 0.3)                     # silence with the start sound in it
e = engines([("", []), ("Yeah.", [(0.6, 0.8)])])
check("silence with the start sound in it: not tried again (that is where junk words come from)", e.listen(W.normalize_audio(tinked)) == ("", True) and e.parakeet.calls == 1, (W.unheard_speech(W.normalize_audio(tinked)), e.parakeet.calls))
word = np.concatenate((noise(0.3), voice(0.14, 0.2), noise(0.3)))                # a very short word: under MISS_EMPTY_S of voice
e = engines([("", []), ("Ja.", [(0.8, 0.95)])])
check("very short word, nothing heard at first: tried again with padding", W.MISS_RETRY_S <= W.unheard_speech(word) < W.MISS_EMPTY_S and e.listen(word) == ("Ja.", True), (W.unheard_speech(word), e.parakeet.calls))
e = engines([("", []), ("", []), ("", []), ("", [])])
check("very short sound, never any words: quiet, no alarm, no slow engines", e.listen(word) == ("", True) and e.parakeet.calls == len(W.PAD_LADDER), e.parakeet.calls)
flat = W.normalize_audio(voice(0.5, 0.2) * 0 + (0.2 * np.sin(2 * np.pi * 180 * np.arange(8000) / SR)).astype(np.float32))   # one held vowel, edge to edge
e = engines([("", []), ("Ja.", [(1.1, 1.4)])])
check("one steady sound from edge to edge, nothing heard: not tried again", W.unheard_speech(flat) == 0.0 and e.listen(flat) == ("", True) and e.parakeet.calls == 1, (W.unheard_speech(flat), e.parakeet.calls))
e = engines([("No times.", None)])
check("no word times -> accept", e.listen(a) == ("No times.", True) and e.parakeet.calls == 1)
e = engines([("One.", [(0.9, 1.0)]), ("One two three.", [(1.3, 1.5), (1.6, 2.0), (2.05, 2.25)])])
r = e.listen(two)
check("incomplete -> more complete retry wins", r[0] == "One two three." and e.parakeet.calls >= 2, (r, e.parakeet.calls, logs[-1]))
e = engines([("One.", [(0.9, 1.0)]), ("One.", [(1.4, 1.5)]), ("One.", [(0.7, 0.8)])])
r = e.listen(two)
check("never complete -> text kept, flagged", r == ("One.", False), (r, logs[-1]))
class Boom:
    def transcribe_timed(self, a): raise RuntimeError("gpu")
e = engines([], whisper_text="Fallback."); e.parakeet = Boom()
check("parakeet crash -> fallback engine", e.listen(a) == ("Fallback.", True))
check("transcribe_samples still a string", engines([("Hi.", full)]).transcribe_samples(a) == "Hi.")

# 3b. long takes are heard in pieces, cut at pauses
sent_ = lambda sec: np.concatenate((voice(sec), noise(0.6)))
long_audio = np.concatenate([sent_(3.4) for _ in range(20)])          # 80 s: 3.4 s of voice, 0.6 s pause, ...
pieces = W.split_at_pauses(long_audio)
check("split: nothing lost, order kept", np.array_equal(np.concatenate(pieces), long_audio), [round(p_.size / SR, 1) for p_ in pieces])
check("split: pieces of about 20 s, never near the limit", len(pieces) == 4 and all(14 < p_.size / SR < 30 for p_ in pieces), [round(p_.size / SR, 1) for p_ in pieces])
edges = [float(np.sqrt(np.mean(p_[:1600] ** 2))) for p_ in pieces[1:]] + [float(np.sqrt(np.mean(p_[-1600:] ** 2))) for p_ in pieces[:-1]]
check("split: every cut lies in a pause", max(edges) < 0.01, [round(x, 4) for x in edges])
check("split: short audio stays whole", len(W.split_at_pauses(long_audio[: 20 * SR])) == 1)
nopause_ = voice(70.0)
pp = W.split_at_pauses(nopause_)
check("split: no pauses at all still gives pieces under the limit", len(pp) == 3 and all(p_.size / SR < 30 for p_ in pp) and sum(p_.size for p_ in pp) == nopause_.size, [round(p_.size / SR, 1) for p_ in pp])
class Count(FakeParakeet):
    def transcribe_timed(self, audio):
        self.sizes = getattr(self, "sizes", []) + [audio.size / SR]
        n = audio.size // 320; r = np.sqrt(np.mean(audio[: n * 320].reshape(n, 320) ** 2, axis=1))
        loud = np.nonzero(r > 0.3 * r.max())[0]
        return f"piece{len(self.sizes)}", [(i * 0.02, i * 0.02 + 0.3) for i in loud[::10]]
e = W.Engines(cfg); e.parakeet = Count([])
r = e.listen(long_audio)
check("long take: heard piece by piece, joined in order", r == ("piece1 piece2 piece3 piece4", True) and max(e.parakeet.sizes) < 30, (r, [round(x, 1) for x in e.parakeet.sizes]))
e = W.Engines(cfg); e.parakeet = Count([]); r = e.listen(long_audio[: 30 * SR])
check("30 s take: still one decode", r == ("piece1", True) and len(e.parakeet.sizes) == 1, r)
class Hole(Count):
    def transcribe_timed(self, audio):
        text, spans = super().transcribe_timed(audio)
        return ("", []) if len(self.sizes) >= 2 and not hasattr(self, "gave") and audio.size / SR > 10 and (setattr(self, "n2", getattr(self, "n2", 0) + 1) or self.n2 <= 4) else (text, spans)
e = W.Engines(cfg); e.parakeet = Hole([]); e.whisper = type("FW", (), {"available": lambda self: False})()
r = e.listen(long_audio, rescue=False)
check("long take: a piece with speech but no words makes the whole take incomplete", r[1] is False and r[0].startswith("piece1"), r)

# 4. chunker
def run_chunker(fn, audio, rate=48000, min_s=15.0, max_s=30.0):
    ch = W.LiveChunker(fn, in_rate=rate, min_s=min_s, max_s=max_s)
    up = np.repeat(audio, rate // SR)
    for i in range(0, up.size, 480): ch.feed(up[i:i + 480])
    return ch.finish(timeout=5.0), ch
sent = lambda s: np.concatenate((voice(s), noise(0.7)))
long_take = np.concatenate([sent(4.0) for _ in range(9)])           # ~42 s with pauses
seen = []
(res, ch) = run_chunker(lambda seg: (seen.append(seg.size / SR) or f"chunk{len(seen)}", True), long_take)
check("long take chunks after 15s", res[0] is not None and res[1] >= 2 and min(seen[:-1]) >= 14.5, (res, [round(x, 1) for x in seen]))
check("no audio lost between chunks", abs(sum(seen) - (long_take.size / SR - W.TRIM_END_S)) < 0.1, (sum(seen), long_take.size / SR))
seen = []
(res, ch) = run_chunker(lambda seg: (seen.append(1) or "x", True), np.concatenate([sent(4.0) for _ in range(3)]))
check("14s take is not chunked", res == (None, 0) and not seen, res)
(res, ch) = run_chunker(lambda seg: ("", False), long_take)
check("incomplete chunk -> full pass", res == (None, 0), (res, logs[-1]))
(res, ch) = run_chunker(lambda seg: ("", True), long_take)
check("silent chunks -> empty text, caller does full pass", res[0] == "" , res)
(res, ch) = run_chunker(lambda seg: ("Thanks for watching.", True), long_take)
check("stock-phrase chunk -> full pass, not a silent drop", res == (None, 0), res)
slow_calls = []
def slow_fn(seg):
    slow_calls.append(1); time.sleep(1.2); return ("x", True)
ch = W.LiveChunker(slow_fn, in_rate=SR, min_s=15.0, max_s=30.0)
for i in range(0, long_take.size, 1600): ch.feed(long_take[i:i + 1600])
res = ch.finish(timeout=0.3); time.sleep(3.0)
check("chunker stops decoding after a finish timeout", res == (None, 0) and len(slow_calls) <= 1, (res, len(slow_calls)))
check("long real sentence starting with 'ondertiteling door' is kept",
      not W.is_hallucination("Ondertiteling door mij toegevoegd en daarna heb ik de video opnieuw geupload naar het kanaal van de klant") and W.is_hallucination("Ondertiteling door de Amara.org gemeenschap"))
nopause = voice(70.0)
seen = []
(res, ch) = run_chunker(lambda seg: (seen.append(seg.size / SR) or "y", True), nopause)
check("no pauses: cut at 30s cap", res[0] is not None and max(seen) <= 30.5, [round(x, 1) for x in seen])

# 5. fix deadline
app = W.WhisperApp(cfg)
class Slow:
    def __init__(self, delay, out=None, boom=False): self.delay, self.out, self.boom = delay, out, boom
    def fix(self, text, language=None):
        time.sleep(self.delay)
        if self.boom: raise RuntimeError("x")
        return self.out or text.upper()
app.cleaner = Slow(0.05)
check("fast fix used", app._fix("hello world this is a test", "en") == "HELLO WORLD THIS IS A TEST")
app.cleaner = Slow(4.0); t = time.monotonic(); out = app._fix("hello world this is a test", "en"); dt = time.monotonic() - t
check("slow fix -> typed as heard at deadline", out == "hello world this is a test" and 2.0 <= dt < 2.6 and app._fix_off_until > time.monotonic(), (round(dt, 2), logs[-1]))
t = time.monotonic(); out = app._fix("second take right after", "en"); dt = time.monotonic() - t
check("fixer paused after a miss", out == "second take right after" and dt < 0.05, round(dt, 3))
app._fix_off_until = 0; app.cleaner = Slow(0.0, boom=True)
check("fixer exception -> text kept", app._fix("some words here", "en") == "some words here", logs[-1])
# cloud fixer: one late-but-working answer lifts the pause, a second one in a row does not
app._fix_off_until = 0; app._fix_misses = 0; app.cleaner = Slow(0.0)
long_text = " ".join(["word"] * 60)
check("cloud fixer handles a long take", app._fix(long_text, "en") == long_text.upper(), logs[-1])
app.cleaner = Slow(2.6)
out = app._fix("hello world this is a test", "en"); paused = app._fix_off_until > time.monotonic(); time.sleep(0.8)
check("late but working fixer is not left paused", out == "hello world this is a test" and paused and app._fix_off_until == 0.0, (out, paused, app._fix_off_until))
out = app._fix("hello world this is a test", "en"); time.sleep(0.8)
check("slow twice in a row: now it rests, late answer or not", out == "hello world this is a test" and app._fix_off_until > time.monotonic(), app._fix_off_until)
app._fix_off_until = 0; app.cleaner = Slow(0.0); app._fix("an answer in time again", "en"); app.cleaner = Slow(2.6)
app._fix("hello world this is a test", "en"); time.sleep(0.8)
check("an answer in time forgives earlier misses", app._fix_off_until == 0.0, app._fix_off_until)
class Same:
    def fix(self, text, language=None): time.sleep(2.6); return text
app._fix_misses = 0; app.cleaner = Same(); app._fix("hello world this is a test", "en"); time.sleep(0.8)
check("late and unchanged (providers failed) stays paused", app._fix_off_until > time.monotonic())
app._fix_off_until = 0; app._fix_misses = 0

# Groq down: straight to the fallback for a minute instead of stalling every take
import cleanup as C
class FB:
    def __init__(self): self.calls = 0
    def fix(self, text, language=None): self.calls += 1; return text.upper()
g = C.GroqCleaner("k", "qwen/qwen3.8-27b", FB(), lambda m: logs.append(m), [])
asks = []
def boom(text, language=None): asks.append(1); raise OSError("handshake timed out")
g._ask = boom
r1 = g.fix("some words to fix here", "en"); r2 = g.fix("some more words to fix", "en")
check("groq failure -> fallback, then skipped for a minute", r1.isupper() and r2.isupper() and len(asks) == 1 and g.fallback.calls == 2, (len(asks), g.fallback.calls))
warmed = []
g.http.warm = lambda: warmed.append("groq"); g.fallback.warm = lambda: warmed.append("fallback"); g.warm()
check("groq down: the stand-in is warmed, not groq", warmed == ["fallback"], warmed)
g.down_until = 0.0; g.warm(); g.fix("back again after a minute", "en")
check("groq is tried again afterwards", len(asks) == 2 and warmed == ["fallback", "groq"], warmed)

# local model: gets its deadline, and too-long takes are skipped for a while (never forever)
class Local:
    timeout = 10.0
    def __init__(self, per_word): self.per_word = per_word; self.seen = []
    def fix(self, text, language=None):
        need = self.per_word * len(text.split()); self.seen.append(self.timeout)
        time.sleep(min(need, self.timeout)); self.timed_out = need > self.timeout
        return text if need > self.timeout else text.upper()
medium = " ".join(["word"] * 20)
app._fix_off_until = 0; app.cleaner = Local(0.01)
check("local model: deadline handed to the model, take fixed", app._fix(medium, "en") == medium.upper() and abs(app.cleaner.seen[-1] - 3.2) < 0.01, app.cleaner.seen)
app.cleaner = Local(0.3)
t = time.monotonic(); out = app._fix(medium, "en"); dt = time.monotonic() - t
check("local model cut off at its deadline; once is no reason to skip anything", out == medium and 3.1 < dt < 3.9 and app._fix_off_until == 0.0 and app._fix_too_long[0] > 10 ** 6, (round(dt, 2), app._fix_too_long))
app.cleaner = Local(0.01)
check("local model: next take is tried and fixed (a cold start is forgiven)", app._fix(long_text, "en") == long_text.upper() and app._fix_slow == 0)
app.cleaner = Local(0.3); app._fix(medium, "en"); app._fix(medium, "en")
check("local model too slow twice in a row -> takes that long are skipped", app._fix_too_long[0] == 20, app._fix_too_long)
t = time.monotonic(); out = app._fix(long_text, "en"); dt = time.monotonic() - t
check("local model: longer take right after is typed as heard at once", out == long_text and dt < 0.05, round(dt, 3))
check("local model: shorter take still fixed", app._fix("just five words right here", "en") == "JUST FIVE WORDS RIGHT HERE")
app._fix_too_long = (20, time.monotonic() - 601); app.cleaner = Local(0.01)
check("local model: tried again after 10 minutes", app._fix(long_text, "en") == long_text.upper())

# 6. _process end to end with fakes
class Hud:
    def __init__(self): self.events = []
    def set(self, m): self.events.append(("set", m))
    def flash(self, m, s, **info): self.events.append(("flash", m)); self.info = info
import io, contextlib, json
def process(raw, script, whisper_text=None, cleaner=None, lang="auto"):
    app = W.WhisperApp(W.merge(cfg, {"output": {"paste": False}})); app.hud = Hud(); app.cleaner = cleaner
    app.engines = engines(script, whisper_text); logs.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): app._process(raw, 48000, None, lang)
    return buf.getvalue().strip(), list(logs), app
out, lg, app = process(a, [("Hello there.", [(0.8, 1.0), (1.1, 1.5), (1.55, 1.75)])])
check("process: types text", out == "Hello there." and not app.hud.events, (out, lg))
out, lg, app = process(a, [("", []), ("", []), ("", [])])
check("process: speech but nothing -> flash + sound", out == "" and ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg), lg)
out, lg, app = process(noise(3.0, 0.00005), [])
check("process: dead mic -> flash + sound", ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg) and not any("notify" in l for l in lg), lg)
logs.clear(); app._process(noise(3.0, 0.00005), 48000, None, "auto")
check("process: dead mic twice -> notification", any("notify" in l for l in logs), list(logs))
out, lg, app = process(noise(3.0, 0.002) * 3, [("", [])])
check("process: quiet room, said nothing -> flash, no sound", ("flash", "missed") in app.hud.events and not any("<sound" in l for l in lg), lg)
out, lg, app = process(noise(0.3, 0.00005), [])
check("process: brush of the key -> no feedback", not app.hud.events and not any("<sound" in l for l in lg), lg)
out, lg, app = process(noise(0.6, 0.002) * 3, [])
check("process: short take, nothing heard -> grey flash, no sound", ("flash", "missed") in app.hud.events and not any("<sound" in l for l in lg), lg)

# a tap of the key holds the start sound and the key itself, no voice: no engine gets to make a word of it
def press(s, cue=0.015, room=0.002, word=0.0, word_s=0.0):
    x = noise(s, room); x[: int(0.16 * SR)] = 0   # an opening microphone's first moments are empty
    c = int(0.18 * SR); ring = np.sin(2 * np.pi * 1200 * np.arange(640) / SR) * np.repeat([1.0, 0.8], 320) * 1.414
    x[c: c + 640] += (cue * ring).astype(np.float32)   # the start sound: two frames, then gone
    if word:
        w0 = int(0.3 * SR); n = min(int(word_s * SR), x.size - w0); x[w0: w0 + n] += voice(word_s, word)[:n]
    return x
def process_on(device, raw, script, before=None):
    app = W.WhisperApp(W.merge(cfg, {"output": {"paste": False}})); app.hud = Hud(); app.cleaner = None
    app.recorder.device = device; app.engines = engines(script); logs.clear()
    if before: before(app)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): app._process(raw, 48000, None, "auto")
    return buf.getvalue().strip(), list(logs), app
kept_dir = store.DATA_DIR; store.DATA_DIR = Path(tempfile.mkdtemp())
junk = [("Yeah.", [(0.1, 0.2)])]; mac = "MacBook Air Microphone"
out, lg, app = process_on(mac, press(0.31), junk)
check("tap (0.3 s): nothing typed, the engine is not even asked, no flash", out == "" and app.engines.parakeet.calls == 0 and not app.hud.events
      and any("no voice in this 0.3s key press" in l for l in lg), (out, lg, app.hud.events))
out, lg, app = process_on(mac, press(0.9), junk)
check("key held 0.9 s with nothing said: nothing typed, grey flash, no sound", out == "" and app.engines.parakeet.calls == 0
      and app.hud.events == [("flash", "missed")] and not any("<sound" in l for l in lg), (out, lg, app.hud.events))
out, lg, app = process_on(mac, press(0.9, cue=0.15), junk)
check("the same with the speakers ten times louder: still no voice", out == "" and app.engines.parakeet.calls == 0, (out, lg))
out, lg, app = process_on(mac, press(0.7, word=0.05, word_s=0.25), [("Yes.", [(0.3, 0.5)])])
check("one soft word in 0.7 s is typed", out == "Yes." and not any("no voice" in l for l in lg), (out, lg))
out, lg, app = process_on(mac, press(0.7, cue=0.15, word=0.08, word_s=0.25), [("Yes.", [(0.3, 0.5)])])
check("one word next to a loud start sound is typed", out == "Yes.", (out, lg))
thump = press(0.9); thump += (0.2 * np.sin(2 * np.pi * 45 * np.arange(thump.size) / SR)).astype(np.float32)
out, lg, app = process_on(mac, thump, junk)
check("a rumble under the key press is no voice either", out == "" and app.engines.parakeet.calls == 0, (out, lg))
out, lg, app = process_on(mac, np.concatenate((press(0.9), noise(1.5, 0.002))), junk)
check("a longer take is left to the engine, as before", out == "Yeah." and app.engines.parakeet.calls >= 1, (out, lg))
out, lg, app = process_on("Some USB microphone", press(0.9), junk)
check("a microphone Whisper does not know yet: short takes go to the engine, as before", out == "Yeah.", (out, lg))
rows = [json.loads(l) for l in (store.DATA_DIR / "stats.jsonl").read_text().splitlines()]
check("numbers: a tap is counted as no voice, a typed take has its loudness", sum(r["outcome"] == "no_voice" for r in rows) == 4
      and all(r.get("level", 0) > 0 for r in rows if r["outcome"] == "typed"), [(r["outcome"], r.get("level")) for r in rows])
# ... and what counts as a voice follows how loud this person really speaks into this microphone
store.DATA_DIR = Path(tempfile.mkdtemp()); st = store.Stats()
for _ in range(6): st.add(outcome="typed", words=9, mic="other", level=0.05)   # a quiet microphone
soft = press(0.7, cue=0.002, room=0.0005, word=0.014, word_s=0.25)
out, lg, app = process_on("Some USB microphone", soft, [("Yes.", [(0.3, 0.5)])])
check("quiet microphone: a soft word is a voice there (the bar follows its usual level)", out == "Yes." and abs(app._voice_bar() - 0.005) < 1e-6, (out, lg, app._voice_bar()))
out, lg, app = process_on("Some USB microphone", press(0.9, cue=0.004, room=0.0005), junk)
check("quiet microphone: its taps are dropped too, once its level is known", out == "" and app.engines.parakeet.calls == 0, (out, lg))
store.DATA_DIR = Path(tempfile.mkdtemp()); st = store.Stats()
for _ in range(6): st.add(outcome="typed", words=9, mic="builtin", level=0.2)   # someone who speaks loudly
app = W.WhisperApp(cfg); app.recorder.device = mac
check("the bar is a tenth of the usual speech level, within limits", abs(app._voice_bar() - 0.02) < 1e-6 and W.speech_level(voice(2.0, 0.08)) > 0.03, app._voice_bar())
store.DATA_DIR = kept_dir
typed = []
W.paste_text = lambda text, cfg: typed.append(text)
def process_typing(raw, script):
    app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None; app.engines = engines(script); logs.clear()
    app._process(raw, 48000, None, "auto"); return list(logs), app
W.can_type = lambda: False
lg, app = process_typing(a, [("Hello there.", [(0.8, 1.0), (1.1, 1.5), (1.55, 1.75)])])
check("process: cannot type -> flash + sound + warning", ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg) and any("notify" in l for l in lg), lg)
logs.clear(); app.hud.events.clear(); app.engines = engines([("Hello there.", [(0.8, 1.0), (1.1, 1.5), (1.55, 1.75)])]); app._process(a, 48000, None, "auto")
check("process: cannot type, second take -> still flash + sound", ("flash", "missed") in app.hud.events and any("Funk" in l for l in logs) and not any("notify" in l for l in logs), list(logs))
W.can_type = lambda: True
typed.clear(); lg, app = process_typing(a, [("Hello there.", [(0.8, 1.0), (1.1, 1.5), (1.55, 1.75)])])
check("process: can type -> typed, the island says done with the word count", typed == ["Hello there."] and app.hud.events == [("flash", "done")] and app.hud.info == {"words": 2} and not any("<sound" in l for l in lg), (typed, app.hud.events, lg))

# 7. _begin: the pill is only red when the microphone delivers sound
class FakeRec:
    def __init__(self, live_after=None, open_takes=0.0):
        self.live = threading.Event(); self.live_after = live_after; self.open_takes = open_takes; self.rate = 48000
        self.on_chunk = None; self.stale = False; self.stopped = 0; self.started = 0; self.level = 0.0; self.wedged = False; self.device = "fake"
        self.glitches = 0
    def voiced(self, within): return False
    def ready(self, gone=None): return True
    def start(self):
        self.started += 1; self.live.clear(); time.sleep(self.open_takes)
        if self.live_after is not None: threading.Timer(self.live_after, self.live.set).start()
    def stop(self, wait=True): self.stopped += 1; time.sleep(0.9); return np.zeros(0, np.float32)
def begin(live_after, held_for=None, other_key_at=None, release_event_at=None, open_takes=0.0, typing=False, boom=False, late_by=0.0):
    app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None; app.recorder = FakeRec(live_after, open_takes); app.trigger = "right_option"
    app._release_at = app._other_at = time.monotonic() - 30          # the take before this one
    t0 = time.monotonic() - late_by                                   # late_by: the worker was busy that long after the key went down
    app._trigger_held = lambda: held_for is None or time.monotonic() - t0 < held_for
    def event(name, at):                                              # what the keyboard listener does
        if at <= late_by: setattr(app, name, t0 + at)
        else: threading.Timer(at - late_by, lambda: setattr(app, name, time.monotonic())).start()
    if other_key_at is not None: event("_other_at", other_key_at)
    if release_event_at is not None: event("_release_at", release_event_at)
    if typing: app.jobs.put(None)          # the take before this one is still being worked on / typed
    if boom: app._mic_live = lambda *a: 1 / 0
    logs.clear(); err = None
    try: app._begin(t0)
    except Exception as exc: err = exc
    dt = time.monotonic() - t0
    if app.chunker is not None: app.chunker.cancel()
    app.err = err
    return app, dt, list(logs)
no_alarm = lambda app, lg: app.state == W.IDLE and ("set", "listening") not in app.hud.events and not any("<sound" in l or "notify" in l for l in lg) and ("flash", "missed") not in app.hud.events
quiet = lambda app, lg: no_alarm(app, lg) and not app.recorder.stale
app, dt, lg = begin(0.25)
check("begin: normal mic -> dim, then listening + start sound", app.state == W.RECORDING and app.hud.events[0] == ("set", "starting") and ("set", "listening") in app.hud.events and any("Tink" in l for l in lg) and 0.2 < dt < 0.5 and app.recorder.on_chunk is not None, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, held_for=2.5)
check("begin: dead mic, key held 2.5s -> never red, no start sound, says so", app.state == W.IDLE and ("set", "listening") not in app.hud.events and not any("Tink" in l for l in lg) and ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg) and app.recorder.stale and app.recorder.stopped == 1 and app._dead_takes == 1, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, held_for=None)
check("begin: dead mic, key held on -> gives up after the limit", app.state == W.IDLE and dt >= W.MIC_LIVE_WAIT_S and ("flash", "missed") in app.hud.events and app.recorder.stale, round(dt, 2))
app, dt, lg = begin(0.6, held_for=0.15)
check("begin: key brushed while the mic opens (event missed) -> dropped quietly", quiet(app, lg) and not lg, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(0.02, release_event_at=0.15, open_takes=0.3, held_for=0.15)
check("begin: key let go while the stream opens, sound right after -> dropped quietly", quiet(app, lg), (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(0.02, open_takes=0.3, held_for=0.1)
check("begin: same, key-up event missed -> still dropped quietly", quiet(app, lg), (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(0.4, other_key_at=0.1)
check("begin: Option+key while the mic opens -> dropped quietly", quiet(app, lg), (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, held_for=0.2)
check("begin: tap on a slow-closing microphone is not called a dead mic", quiet(app, lg) and dt > 0.9, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, held_for=None, other_key_at=2.4)
check("begin: other key after 2.4s without sound -> no alarm, microphone reset quietly", no_alarm(app, lg) and app.recorder.stale and app._dead_takes == 0, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, held_for=None, other_key_at=1.5)
check("begin: other key after 1.5s without sound -> quiet, a microphone may take that long", quiet(app, lg) and app._dead_takes == 0, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, release_event_at=1.6, held_for=1.6)
check("begin: 1.6s press, no sound yet -> told nothing was typed, not called a dead mic", ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg) and not app.recorder.stale and app._dead_takes == 0, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, release_event_at=0.15, open_takes=1.3, held_for=0.15)
check("begin: tap while a slow (Bluetooth) microphone opens -> quiet, not a dead mic", quiet(app, lg) and app._dead_takes == 0, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(None, release_event_at=1.2, open_takes=1.5, held_for=1.2)
check("begin: spoke 1.2s into a microphone that was still opening -> told nothing was typed, not a dead mic",
      app.state == W.IDLE and ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg) and not app.recorder.stale and app._dead_takes == 0 and ("set", "listening") not in app.hud.events, (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(0.25, held_for=0.0, typing=True)
check("begin: next take started while the last one is still typing -> not dropped", app.state == W.RECORDING and any("Tink" in l for l in lg), (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(0.25, held_for=0.0, typing=True, release_event_at=0.1)
check("begin: same, but the key really was let go -> dropped quietly", quiet(app, lg), (app.hud.events, lg, round(dt, 2)))
app, dt, lg = begin(0.25, boom=True)
check("begin: an error after the microphone opened closes it again", isinstance(app.err, ZeroDivisionError) and app.recorder.stopped == 1 and app.state == W.IDLE and not app._starting, (app.err, app.recorder.stopped))
app, dt, lg = begin(None, other_key_at=0.15, release_event_at=0.3, held_for=0.3)
check("begin: Option+key, then Option let go, microphone not on yet -> still a shortcut: quiet", quiet(app, lg) and not lg, (app.hud.events, lg))
app, dt, lg = begin(None, other_key_at=1.5, release_event_at=1.6, held_for=1.6)
check("begin: slow shortcut on a dead microphone -> no alarm", no_alarm(app, lg) and app._dead_takes == 0, (app.hud.events, lg))
app, dt, lg = begin(0.25, release_event_at=0.1, held_for=0.1, late_by=0.5)
check("begin: tap that was over before we got to it -> nothing happens, microphone not opened", not app.hud.events and not lg and app.recorder.started == 0, (app.hud.events, lg))
app, dt, lg = begin(0.25, release_event_at=0.1, held_for=0.1, late_by=0.5, typing=True)
check("begin: same while the last take is still typing -> no red pill, no sounds", not app.hud.events and not lg and app.recorder.started == 0, (app.hud.events, lg))
app, dt, lg = begin(0.25, release_event_at=1.0, held_for=1.0, late_by=1.3)
check("begin: a 1s press that was over before we got to it -> told nothing was typed", ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg) and app.recorder.started == 0 and app.state == W.IDLE, (app.hud.events, lg))
app, dt, lg = begin(0.25, other_key_at=0.1, late_by=0.5)
check("begin: shortcut that happened before we got to it -> nothing happens", not app.hud.events and not lg and app.recorder.started == 0, (app.hud.events, lg))
for _ in range(2): app, dt, lg = begin(0.25)
check("begin: an old key-up or key press does not stop a new take", app.state == W.RECORDING)

# 8. voice detector on the hard shapes
dense = W.normalize_audio(np.concatenate([voice(0.14, 0.08 * k) for k in (1.0, 0.5, 0.9, 0.45, 1.0, 0.6)]))   # no gaps at all
check("speech with no quiet frame at all still counts as voice", W.unheard_speech(dense) >= 0.25, round(W.unheard_speech(dense), 2))
rustle = noise(3.0, 0.001); rustle[20000:20640] += noise(0.04, 0.006); rustle[30000:30960] += noise(0.06, 0.005)
check("quiet room with a few rustles is not voice", W.unheard_speech(W.normalize_audio(rustle)) < W.MISS_EMPTY_S, W.unheard_speech(W.normalize_audio(rustle)))

# 9. a long take with a stretch where nothing is said: no alarm, no slow rescue for that piece
class Deaf(FakeParakeet):
    def transcribe_timed(self, audio):
        self.calls += 1
        n = audio.size // 320; r = np.sqrt(np.mean(audio[: n * 320].reshape(n, 320) ** 2, axis=1))
        loud = np.nonzero(r > 0.02)[0]
        return ("words", [(i * 0.02, i * 0.02 + 0.3) for i in loud[::10]]) if loud.size > 50 else ("", [])
breath = np.concatenate((noise(8.0, 0.0003), voice(2.5, 0.003), noise(15.5, 0.0003)))   # 26 s, only a long soft sound (4% of the voice)
gap_take = W.normalize_audio(np.concatenate([sent_(3.4) for _ in range(7)] + [breath] + [sent_(3.4) for _ in range(4)]))
asked = []
e = W.Engines(cfg); e.parakeet = Deaf([]); e.scribe = None
e.whisper = type("FW", (), {"available": lambda self: True, "transcribe_samples": lambda self, a, l: asked.append(a.size) or "Thank you."})()
logs.clear(); r = e.listen(gap_take)
check("long take with a silent stretch: complete, the silent piece is not sent to the slow engines", r[1] is True and not asked and "Thank you" not in r[0] and r[0].count("words") >= 2, (r, asked, list(logs)))
check("the same soft sound on its own would count as voice (so the take's level is what decides)", W.unheard_speech(W.normalize_audio(breath)) >= W.MISS_EMPTY_S, round(W.unheard_speech(W.normalize_audio(breath)), 2))
soft = np.concatenate((noise(0.5), voice(3.0, 0.02), noise(0.5)))               # speech at a quarter of the take's loudness
check("a piece spoken at a quarter of the loudness is still checked for skipped speech", W.unheard_speech(soft, [], level=float(np.percentile(W.frame_rms(voice(3.0, 0.08)), 95))) >= 2.0, round(W.unheard_speech(soft, [], level=float(np.percentile(W.frame_rms(voice(3.0, 0.08)), 95))), 2))

# 10. keys
class Q:
    kCGEventSourceUserData, kCGKeyboardEventKeycode, kCGKeyboardEventAutorepeat = 1, 2, 3
    kCGEventFlagsChanged, kCGEventKeyDown, kCGEventKeyUp = 12, 10, 11
    CGEventGetIntegerValueField = staticmethod(lambda event, field: event.get(field, 0))
realQ, W.Quartz = W.Quartz, Q
app = W.WhisperApp(cfg); app.trigger = "f13"
app._handle(Q.kCGEventKeyDown, {2: 105})
for _ in range(5): app._handle(Q.kCGEventKeyDown, {2: 105, 3: 1})
check("F-key trigger: the repeats of a held key are not new presses", app.commands.qsize() == 1, app.commands.qsize())
app.state = W.RECORDING; app._handle(Q.kCGEventKeyDown, {2: W.KEY_ESC, 3: 1})
check("Esc cancels, repeated or not", app.commands.qsize() == 2, app.commands.qsize())
app.trigger = "right_option"; app._other_at = 0.0; app._handle(Q.kCGEventKeyDown, {2: 51, 3: 1})
check("another key that is repeating while Option goes down is still a shortcut", app.commands.qsize() == 3 and app._other_at > 0, app.commands.qsize())
W.Quartz = realQ

# 11. watchdog: a key that reads "up" while the take before is still being typed means nothing
app = W.WhisperApp(cfg); app.hud = Hud(); app._trigger_held = lambda: False; app.tap = None
app.state = W.RECORDING; app.state_since = app.pressed_at = time.monotonic(); app.typed_at = 0.0
app.jobs.put(None); logs.clear()
threading.Thread(target=app._watchdog, daemon=True).start(); time.sleep(0.7)
check("watchdog: key reads up while the last take is still worked on -> the take goes on", app.commands.empty(), list(logs))
app.jobs.get(); app.jobs.task_done(); time.sleep(0.6)
check("watchdog: key up and nothing being typed -> the take is finished", app.commands.qsize() == 1, list(logs))
app._stopping = True
# 12. closing the microphone: stop first, then everything else; a stalled close is waited out
class SlowStream:
    def __init__(self, stop_takes=0.0, close_takes=0.0): self.stop_takes, self.close_takes, self.at = stop_takes, close_takes, {}
    def stop(self): time.sleep(self.stop_takes); self.at["stopped"] = time.monotonic()
    def close(self): time.sleep(self.close_takes); self.at["closed"] = time.monotonic()
def rec_with(stream):
    r = W.Recorder(); r.stream = stream; r.active = True; r.rate = 48000
    r.chunks = [np.full((480, 1), 0.01, np.float32)] * 10
    return r
keep = (W.MIC_REOPEN_WAIT_S, W.MIC_CLOSE_TIMEOUT_S)
class ClosingRec(FakeRec):   # the take before is still closing its microphone, for `closing_for` seconds
    ready = W.Recorder.ready
    def __init__(self, closing_for):
        FakeRec.__init__(self, 0.1); self.closing = threading.Event(); self.closing_since = time.monotonic()
        threading.Timer(closing_for, self.closing.set).start()
def begin_closing(closing_for, held_for=None, other_key_at=None):
    app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None; app.recorder = ClosingRec(closing_for); app.trigger = "right_option"
    app._release_at = app._other_at = time.monotonic() - 30; t0 = time.monotonic()
    app._trigger_held = lambda: held_for is None or time.monotonic() - t0 < held_for
    if held_for is not None: threading.Timer(held_for, lambda: setattr(app, "_release_at", time.monotonic())).start()
    if other_key_at is not None: threading.Timer(other_key_at, lambda: setattr(app, "_other_at", time.monotonic())).start()
    logs.clear(); app._begin(t0); dt = time.monotonic() - t0
    if app.chunker is not None: app.chunker.cancel()
    return app, dt, list(logs)
app, dt, lg = begin_closing(1.0)
check("stalled close, key held: dim until the microphone is free, then a normal take", app.state == W.RECORDING and app.hud.events[0] == ("set", "starting") and any("Tink" in l for l in lg) and 1.0 <= dt < 1.4 and not app.recorder.wedged, (round(dt, 2), lg))
app, dt, lg = begin_closing(3.0, held_for=0.15)
check("stalled close, key brushed: over at once, nothing said", quiet(app, lg) and not lg and dt < 0.3 and app.recorder.started == 0 and not app._starting, (round(dt, 2), app.hud.events, lg))
app, dt, lg = begin_closing(3.0, held_for=1.0)
check("stalled close, key let go after 1s: told nothing was typed, right then", ("flash", "missed") in app.hud.events and any("Funk" in l for l in lg) and 1.0 <= dt < 1.2 and app.recorder.started == 0 and not app.recorder.wedged, (round(dt, 2), app.hud.events, lg))
app, dt, lg = begin_closing(3.0, other_key_at=0.2)
check("stalled close, Option+key: a shortcut, quiet, over at once", quiet(app, lg) and not lg and dt < 0.4 and app.recorder.started == 0, (round(dt, 2), app.hud.events, lg))
class TickStream:
    """Stand-in microphone with an audio thread: it calls the recorder every cycle and goes on doing so
    for `io_stops_after` s into the stop call; the stop call itself returns after `stop_takes` s."""
    def __init__(self, rec, frames=512, rate=48000, io_stops_after=0.015, stop_takes=0.2, close_takes=0.05):
        self.rec, self.frames, self.rate, self.io_stops_after, self.stop_takes, self.close_takes = rec, frames, rate, io_stops_after, stop_takes, close_takes
        self.running, self.at = True, {}
        rec.rate, rec.active, rec.stream = rate, True, self
        threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        block = np.full((self.frames, 1), 0.01, np.float32)
        while self.running:
            self.rec._callback(block, self.frames, None, None); time.sleep(self.frames / self.rate)
    def stop(self):
        time.sleep(self.io_stops_after); self.running = False; self.at["quiet"] = time.monotonic()
        time.sleep(max(0.0, self.stop_takes - self.io_stops_after)); self.at["stopped"] = time.monotonic()
    def close(self): time.sleep(self.close_takes); self.at["closed"] = time.monotonic()
def take_end(**kw):
    r = W.Recorder(); st = TickStream(r, **kw); time.sleep(0.25); logs.clear()
    t0 = time.monotonic(); a = r.stop(wait=False); t1 = time.monotonic()
    return r, st, a, t0, t1
r, st, a, t0, t1 = take_end()
check("close: the take's end waits until the audio thread is quiet, not for the slow stop call", 0.03 <= t1 - t0 < 0.075 and st.at.get("quiet", 9e9) <= t1 and "stopped" not in st.at, round(t1 - t0, 3))
check("close: audio comes back whole", abs(a.size - 0.25 * 16000) < 600 and abs(float(a.mean()) - 0.01) < 1e-4, a.size)
t2 = time.monotonic(); ok_ready = r.ready(); t3 = time.monotonic()
check("close: next take waits for the close, then goes", ok_ready and "closed" in st.at and not r.wedged and not logs and 0.15 < t3 - t0 < 0.4, (round(t3 - t0, 2), list(logs)))
check("close: nothing open -> ready at once", W.Recorder().ready())
r, st, a, t0, t1 = take_end(frames=1024, rate=16000, io_stops_after=0.03)
check("close: slow-cycle microphone (64 ms) -> waits for more than one of its cycles", 0.07 <= t1 - t0 <= 0.16 and st.at.get("quiet", 9e9) <= t1, round(t1 - t0, 3))
st = SlowStream(0.2); r = rec_with(st); t0 = time.monotonic(); r.stop(wait=False); t1 = time.monotonic()
check("close: microphone that never called -> no waiting at all", t1 - t0 < 0.02, round(t1 - t0, 3))
r, st, a, t0, t1 = take_end(io_stops_after=1.2, stop_takes=1.2)
check("stalled stop: the take's end goes on after a moment", 0.14 <= t1 - t0 < 0.25, round(t1 - t0, 3))
time.sleep(0.3); ok_ready = r.ready(); t2 = time.monotonic()
check("stalled stop: the next press waits it out, no restart", ok_ready and not r.wedged and 1.2 <= t2 - t0 < 1.6, round(t2 - t0, 2))
time.sleep(0.05); check("stalled stop: it is written down", any("microphone took 1." in l and "s to close" in l for l in logs), list(logs))
W.MIC_REOPEN_WAIT_S = 1.0
st = SlowStream(30); r = rec_with(st); logs.clear(); t0 = time.monotonic(); r.stop(wait=False); time.sleep(0.2); ok_ready = r.ready(); t2 = time.monotonic()
check("stuck microphone: given up on, counted from when the close began", not ok_ready and r.wedged and 0.95 <= t2 - t0 < 1.3 and any("still not closed" in l for l in logs), round(t2 - t0, 2))
t3 = time.monotonic(); r.wedged = False; ok_ready = r.ready(); t4 = time.monotonic()
check("stuck microphone: a later press gives up at once", not ok_ready and r.wedged and t4 - t3 < 0.1, round(t4 - t3, 2))
st = SlowStream(30); r = rec_with(st); logs.clear(); r.stop(wait=False); t3 = time.monotonic(); ok_ready = r.ready(lambda: time.monotonic() - t3 > 0.2); t4 = time.monotonic()
check("stalled stop: key let go -> the wait ends there, no restart", not ok_ready and not r.wedged and 0.2 <= t4 - t3 < 0.35 and not logs, (round(t4 - t3, 2), list(logs)))
time.sleep(1.05 - (time.monotonic() - t3)); ok_ready = r.ready(lambda: True)
check("stuck microphone: found out even when every press is short", not ok_ready and r.wedged)
W.MIC_CLOSE_TIMEOUT_S = 0.4
st = SlowStream(0.0, 30); r = rec_with(st); logs.clear(); t0 = time.monotonic(); r.stop(); t1 = time.monotonic()
check("discard: waits for the close, says when it is slow", 0.38 <= t1 - t0 < 0.7 and any("slow to close" in l for l in logs), (round(t1 - t0, 2), list(logs)))
W.MIC_REOPEN_WAIT_S, W.MIC_CLOSE_TIMEOUT_S = keep

# 13. sounds go through a waiting helper, never a program started in the middle of a take
import os, subprocess, tempfile
box = tempfile.mkdtemp(); played = os.path.join(box, "played")
with open(os.path.join(box, "afplay"), "w") as fh: fh.write(f'#!/bin/sh\necho "$1" >> "{played}"\n')
os.chmod(os.path.join(box, "afplay"), 0o755); old_path = os.environ["PATH"]; os.environ["PATH"] = box + os.pathsep + old_path
def played_now(wait=0.4):
    time.sleep(wait)
    return sorted(open(played).read().split("\n")[:-1]) if os.path.exists(played) else []
def kids(pid): return subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
on, off = {"ui": {"sounds": True}}, {"ui": {"sounds": False}}
W._player = None; real_play(off, "/x/Tink.aiff"); real_play(off, "")
check("sounds off: nothing played, no helper", W._player is None and played_now(0.1) == [])
real_play(on, ""); helper = W._player
check("sounds: helper waits, nothing played yet", helper is not None and helper.poll() is None and played_now(0.2) == [])
t0 = time.perf_counter(); real_play(on, "/x/Tink.aiff"); took = time.perf_counter() - t0; real_play(on, "/x/My Pop.aiff")
check("sounds: played by the same helper, names with spaces too", played_now() == ["/x/My Pop.aiff", "/x/Tink.aiff"] and W._player is helper, played_now(0))
check("sounds: asking takes next to no time", took < 0.002, f"{took * 1000:.2f} ms")
for _ in range(60): real_play(on, "/x/Tink.aiff")
check("sounds: 60 in a row all played, none left hanging", len(played_now(1.0)) == 62 and kids(helper.pid) == [], (len(played_now(0)), kids(helper.pid)))
helper.kill(); helper.wait(); real_play(on, "/x/Funk.aiff")
check("sounds: helper gone -> a new one, sound still played", W._player is not helper and W._player.poll() is None and played_now().count("/x/Funk.aiff") == 1)
class Broken:
    stdin = None
    def poll(self): return None
live_helper = W._player; W._player = Broken()
try: real_play(on, "/x/Basso.aiff"); err = None
except Exception as exc: err = exc
check("sounds: helper unusable -> played the old way, no error", err is None and played_now().count("/x/Basso.aiff") == 1, err)
live_helper.stdin.close(); live_helper.wait(timeout=3)
check("sounds: helper ends when Whisper does", live_helper.poll() is not None)
# notifications and settings panes are started by the same waiting helper, never by Whisper itself
for name in ("osascript", "open"):
    with open(os.path.join(box, name), "w") as fh: fh.write(f'#!/bin/sh\nprintf "%s|" "{name}" "$@" >> "{played}.side"; echo >> "{played}.side"\n')
    os.chmod(os.path.join(box, name), 0o755)
W._player = None; ready = W.helper(); waiting = W._player
real_notify('Say "hi"', "It's a\nmessage; $(rm -rf x) `y`"); real_open_settings("microphone"); time.sleep(0.5)
side = open(played + ".side").read().splitlines() if os.path.exists(played + ".side") else []
check("notification and settings pane: started by the waiting helper, quotes and all, nothing run as a command",
      ready and W._player is waiting and kids(waiting.pid) == []
      and any(l.startswith("osascript|-e|on run argv|") and l.endswith("|It's a message; $(rm -rf x) `y`|Say \"hi\"|") for l in side)
      and any(l.startswith("open|x-apple.systempreferences:") and "Privacy_Microphone" in l for l in side), side)
waiting.stdin.close(); waiting.wait(timeout=3); W._player = Broken(); os.environ["PATH"] = "/nonexistent"
try: real_notify("Whisper restarting", "the Mac has no room for one more program"); real_open_settings("microphone"); err = None
except Exception as exc: err = exc
check("notification: never an error, whatever the Mac is short of", err is None, err)
os.environ["PATH"] = old_path; W._player = None

# 14. history and numbers kept on the Mac
import json, tempfile, stat as _stat
import store as S
tmp = Path(tempfile.mkdtemp())
h = S.History(tmp / "d" / "history.json", keep=3, days=7)
check("history: empty at first", h.items() == [])
check("history: blank text is not kept", h.add("   ") is None and h.items() == [])
t0 = time.time()
for n, txt in enumerate(["one two", "three", "vier vijf zes", "seven"]):
    h.add(txt, app="Notes", language="en", when=t0 + n)
got = h.items()
check("history: newest first, only the last 3", [i["text"] for i in got] == ["seven", "vier vijf zes", "three"], [i["text"] for i in got])
check("history: counts words, keeps the app", got[1]["words"] == 3 and got[1]["app"] == "Notes")
check("history: ids differ", len({i["id"] for i in got}) == 3)
check("history: file and folder are private", _stat.S_IMODE(os.stat(tmp / "d" / "history.json").st_mode) == 0o600
      and _stat.S_IMODE(os.stat(tmp / "d").st_mode) == 0o700)
h2 = S.History(tmp / "d" / "history.json", keep=3, days=7)
check("history: survives a restart", [i["text"] for i in h2.items()] == ["seven", "vier vijf zes", "three"])
check("history: get by id", h2.get(got[0]["id"])["text"] == "seven" and h2.get("nope") is None)
h3 = S.History(tmp / "d" / "history.json", keep=3, days=7)
h3.add("old", when=time.time() - 8 * 86400)
check("history: older than a week is dropped", "old" not in [i["text"] for i in h3.items()])
(tmp / "d" / "history.json").write_text("{broken")
check("history: a damaged file starts empty, no error", S.History(tmp / "d" / "history.json").items() == [])
h4 = S.History(tmp / "d" / "history.json"); h4.enabled = False
check("history: switched off keeps nothing", h4.add("secret") is None and h4.items() == [])
h2.clear()
check("history: clear", S.History(tmp / "d" / "history.json").items() == [])
same_ms = S.History(tmp / "e.json")
a1 = same_ms.add("a", when=1000.0); a2 = same_ms.add("b", when=1000.0)
check("history: two in the same millisecond get different ids", a1["id"] != a2["id"])

st = S.Stats(tmp / "d" / "stats.jsonl", keep=10)
row = st.add(outcome="typed", total=1.23456, words=7, lang="nl", fixed=True, text="this is a whole sentence", note="two words")
check("stats: numbers and short labels are kept", row["outcome"] == "typed" and row["total"] == 1.235 and row["words"] == 7 and row["fixed"] is True)
check("stats: anything that looks like a sentence is refused", "text" not in row and "note" not in row, row)
check("stats: a long word is refused too", "x" not in st.add(x="a" * 25))
for n in range(30):
    st.add(n=n)
rows = st.rows()
check("stats: the file is trimmed to the newest rows", 10 <= len(rows) <= 12 and rows[-1]["n"] == 29, len(rows))
check("stats: file is private", _stat.S_IMODE(os.stat(tmp / "d" / "stats.jsonl").st_mode) == 0o600)
check("stats: filter and last", [r["n"] for r in st.rows(last=2)] == [28, 29] and st.rows(n=29)[0]["n"] == 29)
check("stats: missing file -> no rows", S.Stats(tmp / "none.jsonl").rows() == [])
raw = (tmp / "d" / "stats.jsonl").read_text()
check("stats: no sentence ever reaches the file", "whole sentence" not in raw and "two words" not in raw)

check("change: same", S.change_kind("Hi there.", "Hi there.") == "same")
check("change: marks only", S.change_kind("hi there", "Hi, there!") == "marks")
check("change: words removed", S.change_kind("um hi uh there there", "Hi there.") == "removed")
check("change: rewrite", S.change_kind("hi their", "Hi there.") == "rewrite")
check("percentile", S.percentile([1, 2, 3, 4, 5], 50) == 3 and S.percentile([1, 2, 3, 4, 5], 100) == 5 and S.percentile([], 50) != S.percentile([], 50))

# 15. nothing is lost, nothing private is written down
spoken = np.concatenate((noise(0.3), voice(1.0), noise(0.3)))
store.DATA_DIR = Path(tempfile.mkdtemp())
hello = [("Hello there.", [(0.8, 1.0), (1.1, 1.5), (1.55, 1.75)])]
W.can_type = lambda: True
seen_at_typing = []
app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None; app.engines = engines(hello); logs.clear()
W.paste_text = lambda text, c: seen_at_typing.append([i["text"] for i in app.history.items()])
app._process(spoken, 48000, None, "auto")
check("history: the words are kept before they are typed", seen_at_typing == [["Hello there."]], seen_at_typing)
rows = app.stats.rows()
check("numbers: one row per take with outcome and timings", len(rows) == 1 and rows[0]["outcome"] == "typed" and rows[0]["words"] == 2
      and rows[0]["v"] == W.VERSION and rows[0]["total"] >= 0 and rows[0]["fixed"] == "none" and rows[0]["mic"] == "other", rows)
check("numbers and log hold not a word of the dictation", "Hello" not in (store.DATA_DIR / "stats.jsonl").read_text()
      and not any("Hello" in l or "there." in l for l in logs) and any("2 words" in l for l in logs), list(logs))
app.hud.events.clear(); app.engines = engines([("", []), ("", []), ("", [])]); app._process(spoken, 48000, None, "auto")
check("missed take: the island says so in words", ("flash", "missed") in app.hud.events and "catch" in app.hud.info.get("text", ""), app.hud.info)
check("missed take: counted, not in the history", app.stats.rows()[-1]["outcome"] == "missed" and len(app.history.items()) == 1, app.stats.rows()[-1])
app.hud.events.clear(); app._process(noise(3.0, 0.00005), 48000, None, "auto")
check("dead microphone: the island names the microphone", "No sound from" in app.hud.info.get("text", "") and app.stats.rows()[-1]["outcome"] == "dead_mic", app.hud.info)

# the grammar fix shares the take's time budget; a late answer still reaches the history
typed.clear(); W.paste_text = lambda text, c: typed.append(text)
app = W.WhisperApp(cfg); app.hud = Hud(); app.engines = engines([("um hello there this is a longer sentence to fix", full)]); app.cleaner = Slow(0.0)
app._process(spoken, 48000, None, "en")
check("fix in time: fixed text typed and kept", typed == ["UM HELLO THERE THIS IS A LONGER SENTENCE TO FIX"] and app.history.items()[0]["text"] == typed[0]
      and app.stats.rows()[-1]["fixed"] == "marks", (typed, app.stats.rows()[-1]))
typed.clear(); app.engines = engines([("um hello there this is a longer sentence to fix", full)]); app.cleaner = Slow(2.6, out="Hello there, this is a longer sentence to fix.")
t = time.monotonic(); app._process(spoken, 48000, None, "en"); dt = time.monotonic() - t
first = app.history.items()[0]["text"]; time.sleep(0.9)
check("slow fix: typed as heard at the deadline", typed == ["um hello there this is a longer sentence to fix"] and 2.0 <= dt < 2.9 and first == typed[0], (typed, round(dt, 2)))
check("slow fix: the better version reaches the history when it arrives", app.history.items()[0]["text"] == "Hello there, this is a longer sentence to fix."
      and app.history.items()[0].get("improved") is True, app.history.items()[0])
budgets = []
class Timed(Slow):
    def fix(self, text, language=None): budgets.append(1); return super().fix(text, language)
app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = Timed(0.0)
orig_fix = app._fix
app._fix = lambda text, lang, limit=None, late=None: (budgets.append(round(limit, 1)), orig_fix(text, lang, limit=limit, late=late))[1]
class SlowEngines:
    language = "en"
    def __init__(self, wait): self.wait = wait
    def listen(self, audio, lang=None, rescue=True): time.sleep(self.wait); return "um hello there this is a longer sentence to fix", True
    def active_engine_name(self, lang=None): return "parakeet"
    def redo_dutch(self, audio, deadline): return ""
app.engines = SlowEngines(0.0); app._process(spoken, 48000, None, "en")
check("budget: about 3 s for a short take's fix", 2.8 <= budgets[0] <= 3.2, budgets)
budgets.clear(); app.engines = SlowEngines(2.5); app._process(spoken, 48000, None, "en")
check("budget: a slow local engine still leaves the fix 1.2 s", 1.0 <= budgets[0] <= 1.3, budgets)
app.cfg = W.merge(cfg, {"cleanup": {"enabled": False}}); budgets.clear(); app.engines = SlowEngines(0.0); app._process(spoken, 48000, None, "en")
check("grammar fix switched off in the menu -> not asked", budgets == [], budgets)
redo_limits = []
class Dutch(SlowEngines):
    def listen(self, audio, lang=None, rescue=True): return "dit is een nederlandse zin", True
    def redo_dutch(self, audio, deadline): redo_limits.append(deadline); return "Dit is een Nederlandse zin."
app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None; app.engines = Dutch(0.0); typed.clear(); app._process(spoken, 48000, None, "nl")
check("Dutch redo: used, and held to the budget", typed == ["Dit is een Nederlandse zin."] and 2.4 <= redo_limits[0] <= 2.7 and app.stats.rows()[-1]["redo"] == "marks", (typed, redo_limits, app.stats.rows()[-1]))

# typing an earlier dictation again goes through the same queue as the takes
app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None
item = app.history.add("Type me again please.", app="Notes")
typed.clear(); app.type_again(item["id"]); job = app.jobs.get(); app._type_again(job[1]); app.jobs.task_done()
check("paste again: typed, island says done", job[0] == "again" and typed == ["Type me again please."] and app.hud.events == [("flash", "done")], (job, typed, app.hud.events))
typed.clear(); app._type_again("no-such-id")
check("paste again: an entry that is gone types nothing", typed == [])

# the sound of a take is on disk from key release until its text is in the history
class EndRec(FakeRec):
    def stop(self, wait=True): self.stopped += 1; return spoken
app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None; app.recorder = EndRec(); app.engines = engines(hello)
app.state = W.RECORDING; app.pressed_at = time.monotonic() - 2.0; app._end(time.monotonic())
job = app.jobs.get()
files = list((store.DATA_DIR / "pending").glob("*.npy"))
check("key let go: the take is on disk before it is worked on", job[0] == "take" and len(files) == 1 and job[5] == files[0], (job[0], files))
saved = np.load(files[0]).astype(np.float32) / 32767.0
check("pending: it is the same sound", saved.size == spoken.size and float(np.max(np.abs(saved - spoken))) < 1e-3)
app3 = W.WhisperApp(W.merge(cfg, {"hotkey": {"min_seconds": 0.3}})); app3.hud = Hud(); app3.cleaner = None; app3.recorder = EndRec(); logs.clear()
app3.state = W.RECORDING; app3.pressed_at = time.monotonic() - 0.1; app3._end(time.monotonic())
check("key let go: a tap is said in the log, and nothing is kept or worked on", app3.jobs.empty() and any("too short for a dictation" in l for l in logs)
      and len(list((store.DATA_DIR / "pending").glob("*.npy"))) == 1, list(logs))
app2 = W.WhisperApp(cfg); app2.hud = Hud(); app2.cleaner = None; app2.engines = engines(hello)   # "the next start"
left = app2.pending.leftovers()
check("after a crash: the next start finds the take", len(left) == 1 and left[0].stem.endswith("-auto"), [l.name for l in left])
typed.clear(); logs.clear(); before = len(app2.history.items()); app2._recover(left)
check("after a crash: it lands in the history, is not typed, and the island says so",
      len(app2.history.items()) == before + 1 and app2.history.items()[0]["text"] == "Hello there." and typed == []
      and ("flash", "note") in app2.hud.events and "Recovered 1 dictation" in app2.hud.info["text"] and not list((store.DATA_DIR / "pending").glob("*")), (typed, app2.hud.events, logs))
p1 = app2.pending.save(spoken, "nl"); l1 = app2.pending.leftovers(); t1 = app2.pending.load(l1[0]); l2 = app2.pending.leftovers()
check("a take that was being tried when Whisper died is not tried again", len(l1) == 1 and t1[2] == "nl" and t1[1].size == spoken.size and l2 == [] and not list((store.DATA_DIR / "pending").glob("*")), (l1, l2))
app.pending.done(job[5])

# settings chosen in the menu bar
state_file = Path(tempfile.mkdtemp()) / "state.json"; W.STATE_PATH = state_file
W.save_state(language="nl"); W.save_state(sounds=False, dictionary=["Malaga", " ", "Dory"], fix=False, trigger="fn")
check("settings: saved in one step, nothing left behind", W.load_state()["language"] == "nl" and [f.name for f in state_file.parent.iterdir()] == ["state.json"], list(state_file.parent.iterdir()))
c2 = W.apply_settings(W.merge(cfg, {}))
check("settings: the menu bar's choices win over config.toml", c2["ui"]["sounds"] is False and c2["model"]["dictionary"] == ["Malaga", "Dory"]
      and c2["cleanup"]["enabled"] is False and c2["hotkey"]["trigger"] == "fn", (c2["ui"], c2["model"]["dictionary"]))
c3 = W.apply_settings(W.merge(cfg, {}), {"trigger": "banana", "sounds": "yes"})
check("settings: nonsense in the file is ignored", c3["hotkey"]["trigger"] == cfg["hotkey"]["trigger"] and c3["ui"]["sounds"] == cfg["ui"]["sounds"])
check("mic kind", W.mic_kind("MacBook Air Microphone") == "builtin" and W.mic_kind("Dory's AirPods Pro") == "bluetooth" and W.mic_kind("Scarlett 2i2") == "other")

# 16. cloud connections after sleep, and a local fixer that died
import cleanup as C
kc = C._KeepAliveClient("example.invalid", 1.0); opened = []
kc._open = lambda: opened.append(1) or setattr(kc, "last_used", time.time())
class Sock: sock = object()
kc.conn = Sock(); kc.last_used = time.time() - 5; kc.warm()
check("connection used 5 s ago is kept", opened == [])
kc.last_used = time.time() - 3600; kc.warm()   # the Mac slept: the monotonic clock would say "fresh"
check("connection from before a sleep is opened again", opened == [1], opened)
sc = W.Scribe("k"); so = []
sc._open_locked = lambda: so.append(1) or setattr(sc, "last_used", time.time())
sc.conn = Sock(); sc.last_used = time.time() - 3600; sc.warm()
check("same for the Dutch engine's connection", so == [1], so)
lc = C.Cleaner(Path("/nonexistent/model.gguf"), lambda m: logs.append(m)); starts = []
lc.start = lambda: starts.append(1) or False
logs.clear(); r1 = lc.fix("hello there"); time.sleep(0.3); r2 = lc.fix("hello again"); time.sleep(0.2)
check("local fixer died: text typed as heard, one restart tried, said in the log", r1 == "hello there" and r2 == "hello again" and starts == [1]
      and any("starting it again" in l for l in logs), (starts, logs))
check("local fixer: no dictated words in its log lines", not any("hello" in l for l in logs), logs)
lc.idle = lambda: False; lc._revived_at = -1e9; starts.clear(); lc.fix("x"); time.sleep(0.4)
check("local fixer: not started while a microphone is open", starts == [])
lc.idle = lambda: True; time.sleep(0.4)
check("local fixer: started once the microphone is closed", starts == [1], starts)
lc.stop(); lc._revived_at = -1e9; starts.clear(); lc.fix("x"); time.sleep(0.3)
check("local fixer: never started again after Whisper began to quit", starts == [])
class FakeServer:
    def __init__(self, *a, **k): made.append(self); self.dead = False
    def poll(self): return 0 if self.dead else None
    def terminate(self): self.dead = True
    def wait(self, timeout=None): return 0
    def kill(self): self.dead = True
made = []; real_which, real_popen, real_run2 = C.shutil.which, C.subprocess.Popen, C.subprocess.run
import types
C.shutil.which = lambda name: "/bin/llama-server"; C.subprocess.Popen = FakeServer
C.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout="", returncode=0)
model = Path(tempfile.mkdtemp()) / "model.gguf"; model.write_bytes(b"x")
lc2 = C.Cleaner(model, lambda m: logs.append(m)); lc2._stop_leftovers = lambda: None; got = []
loader = threading.Thread(target=lambda: got.append(lc2.start()), daemon=True); loader.start(); time.sleep(0.4); lc2.stop(); loader.join(3)
check("fixer: Whisper quit while its server was loading -> no error, the server is stopped", got == [False] and len(made) == 1 and made[0].dead, (got, len(made)))
lc3 = C.Cleaner(model, lambda m: logs.append(m)); lc3._stop_leftovers = lambda: None; made.clear()
both = [threading.Thread(target=lc3.start, daemon=True) for _ in range(2)]
for t in both: t.start()
time.sleep(0.5); lc3.stop()
for t in both: t.join(3)
check("fixer: two starts at once make one server, and none is left behind", len(made) == 1 and made[0].dead, len(made))
lc4 = C.Cleaner(model, lambda m: logs.append(m)); calls = []; lc4.start = lambda: calls.append(1) or False; lc4.idle = lambda: False
lc4.fix("x"); time.sleep(0.2); lc4._revived_at = -1e9; lc4.fix("x"); time.sleep(0.2); lc4.idle = lambda: True; time.sleep(0.4)
check("fixer: one restart at a time, however long a dictation keeps the first one waiting", calls == [1], calls)
C.shutil.which, C.subprocess.Popen, C.subprocess.run = real_which, real_popen, real_run2
check("API errors are logged by kind only", C._error_kind({"error": {"type": "rate limit", "message": "secret words here"}}) == "rate_limit" and C._error_kind("x") == "" and C._error_kind({"error": "boom"}) == "")

# 17. the menu bar's choices, the microphone list, the watchdog's long wait, the tidy end
class Fixer:
    def __init__(self, fallback=None): self.names = ["x"]; self.fallback = fallback; self.stopped = 0
    def stop(self): self.stopped += 1
app = W.WhisperApp(W.merge(cfg, {})); app.hud = Hud(); inner = Fixer(); app.cleaner = Fixer(inner)
app.history.add("One to forget.")
app.set_dictionary(["Malaga", "Dory"])
check("menu: dictionary saved, and handed to the fixer and the one it falls back on", W.load_state()["dictionary"] == ["Malaga", "Dory"]
      and app.cleaner.names == ["Malaga", "Dory"] and inner.names == ["Malaga", "Dory"] and app.dictionary() == ["Malaga", "Dory"])
app.set_switch("sounds", False); app.set_switch("history", False); app.set_switch("fix", False); app.set_switch("banana", True)
st = W.load_state()
check("menu: switches saved and applied; history off also forgets", st["sounds"] is False and st["history"] is False and st["fix"] is False and "banana" not in st
      and app.cfg["ui"]["sounds"] is False and app.history.enabled is False and app.cfg["cleanup"]["enabled"] is False and app.history.items() == []
      and app.switches()["history"][1] is False, st)
app.set_switch("history", True); app.set_trigger("fn")
check("menu: the key to hold changes at once", app.trigger == "fn" and W.load_state()["trigger"] == "fn" and app.hint() == "Hold Fn (Globe) to dictate" and app.triggers()[1] == "fn"
      and "f13" not in app.triggers()[0] and "right_option" in app.triggers()[0])
app.state = W.RECORDING; app.set_trigger("right_option")
check("menu: but not in the middle of a take", app.trigger == "fn"); app.state = W.IDLE
app.set_microphone("USB mic")
check("menu: microphone saved", W.load_state()["mic"] == "USB mic" and app.recorder.wanted == "USB mic")
app.menu = object(); app.recorder.device = "Built-in"; app._dead_mic(2.0)
check("dead microphone: the island names it and offers the menu", app.hud.info == {"text": "No sound from Built-in", "action": "Switch"}, app.hud.info)
realQ, real_can = W.Quartz, W.can_type
W.Quartz = type("Q", (), {"CGEventTapIsEnabled": staticmethod(lambda tap: tap == "on")}); W.can_type = lambda: True
app.tap = "on"; app.commit = "abc1234"; app._dead_takes = 0; app.engines.parakeet = object()
check("health: all is well", app.health() == (True, f"Version {W.VERSION} · abc1234 · all checks passed"), app.health())
app._dead_takes = 2; h1 = app.health(); app._dead_takes = 0; app.tap = "off"; h2 = app.health(); app.tap = "on"
W.can_type = lambda: False; h3 = app.health(); app._loading = True; h4 = app.health(); app._loading = False
check("health: says what is wrong", h1 == (False, "No sound from Built-in") and not h2[0] and "listener" in h2[1] and not h3[0] and "Accessibility" in h3[1] and h4 == (False, "Starting up…"), (h1, h2, h3, h4))
W.Quartz, W.can_type = realQ, real_can

class FakeSD:
    def __init__(self):
        self.resets = 0; self.opened = []
        self.devices = [{"name": "Built-in", "max_input_channels": 1}, {"name": "Speakers", "max_input_channels": 0}, {"name": "USB mic", "max_input_channels": 2}]
    def query_devices(self, device=None, kind=None):
        return self.devices[0] if kind == "input" else self.devices[device] if device is not None else list(self.devices)
    def _terminate(self): self.resets += 1
    def _initialize(self): pass
    def InputStream(self, **kw): self.opened.append(kw); return realsd.InputStream()
realsd, real_devices = W.sd, W.audio_devices
fsd = FakeSD(); W.sd = fsd; seen = [((7,), (7, 9))]; W.audio_devices = lambda: seen[0]
r = W.Recorder(); names, default = r.microphones()
check("microphones: listed for the menu, without the outputs", names == ["Built-in", "USB mic"] and default == "Built-in" and fsd.resets == 1, (names, default, fsd.resets))
r.microphones(); check("microphones: nothing changed, so PortAudio is left alone", fsd.resets == 1, fsd.resets)
seen[0] = ((9,), (7, 9)); r.start()
check("take: macOS switched microphones, so PortAudio looks again first", fsd.resets == 2 and fsd.opened[-1]["device"] is None and r.device == "Built-in", (fsd.resets, fsd.opened[-1]))
r.stop(); time.sleep(0.05); r.wanted = "USB mic"; r.start()
check("take: the microphone picked in the menu is the one opened", fsd.opened[-1]["device"] == 2 and r.device == "USB mic", fsd.opened[-1])
seen[0] = ((9,), (7,)); r.microphones()
check("microphones: PortAudio is never restarted under an open microphone", fsd.resets == 2, fsd.resets)
r.stop(); time.sleep(0.05); fsd.devices.pop(); names, _ = r.microphones()
check("microphones: it is once that one is closed", fsd.resets == 3 and names == ["Built-in"], (fsd.resets, names))
r.start(); check("take: the picked microphone is gone, so the one macOS uses", fsd.opened[-1]["device"] is None and r.device == "Built-in", fsd.opened[-1]); r.stop()
W.audio_devices = lambda: None; r2 = W.Recorder(); r2.microphones(); r2.start(); r2.stop()
check("sound devices unknown: PortAudio never restarted for it", fsd.resets == 3, fsd.resets)
# a microphone's first sound can arrive before its start() returns
class EarlySD(FakeSD):
    def InputStream(self, **kw):
        outer = self
        class Stream:
            def start(self):
                outer.free_meanwhile = rec3.free()
                for _ in range(4): kw["callback"](np.full((480, 1), 0.01, np.float32), 480, None, None)
            def stop(self): pass
            def close(self): pass
        return Stream()
W.sd = EarlySD(); rec3 = W.Recorder(); rec3.start(); early = rec3.stop(); time.sleep(0.05)
check("take: sound that arrives while the microphone is still starting is taken at its real rate", abs(early.size - 4 * 160) <= 8 and rec3.rate == 48000, early.size)
check("microphone: one that is being opened is not 'free' (no program is started then)", W.sd.free_meanwhile is False and rec3.free())
W.sd, W.audio_devices = realsd, real_devices
check("sound devices: unknown off a Mac, without an error", W.audio_devices() is None)

app = W.WhisperApp(cfg); app.hud = Hud(); app.tap = None; app._trigger_held = lambda: True
looks = []; app._check_main = lambda now: looks.append(now)
keep_idle = W.WATCHDOG_IDLE_S; W.WATCHDOG_IDLE_S = 0.6; app._wake.clear()
threading.Thread(target=app._watchdog, daemon=True).start(); time.sleep(0.45)
check("watchdog: asleep while nothing is going on", len(looks) == 0, len(looks))
app._wake.set(); time.sleep(0.1)
check("watchdog: a key press wakes it at once", len(looks) == 1, len(looks))
app.state = W.RECORDING; app.state_since = app.pressed_at = time.monotonic(); time.sleep(0.55)
check("watchdog: during a take it looks several times a second", len(looks) >= 4, len(looks))
app._stopping = True; app._wake.set(); W.WATCHDOG_IDLE_S = keep_idle

app = W.WhisperApp(cfg); app.app = object(); asked = []; restarts = []
app.ui = type("UI", (), {"on_main": staticmethod(lambda fn: asked.append(fn))}); app._restart = lambda why: restarts.append(why)
t = time.monotonic(); app._pong_at = t - 10; app._check_main(t); app._check_main(t + 5)
check("main thread: asked to answer, once", len(asked) == 1 and app._ping_at == t, len(asked))
asked[0](); check("main thread: its answer is noted", app._ping_at is None and app._pong_at >= t)
app._pong_at = t - 10; app._check_main(t); app.state = W.RECORDING; app._check_main(t + 31)
check("main thread silent for 31 s during a take: no restart", restarts == [], restarts)
app.state = W.IDLE; app._check_main(t + 31)
check("main thread silent for 31 s with nothing going on: restart", len(restarts) == 1, restarts)

app = W.WhisperApp(cfg); f = Fixer(); app.cleaner = f; stops = []
class Eng:
    class whisper: stop_server = staticmethod(lambda: stops.append("server"))
    def stop(self): stops.append("engines")
app.engines = Eng(); app._cleanup(); app._cleanup()
check("the end: helpers stopped, once, however often it is asked", f.stopped == 1 and stops == ["server", "engines"] and app._stopping, (f.stopped, stops))
app = W.WhisperApp(cfg); app.engines = Eng(); stops.clear(); app.jobs.put(None); app._cleanup()
check("the end: the speech model is not pulled from under a take being read", stops == ["server"], stops)

# 18. sound: down to 16 kHz without folding, the last word, dropped sound, a microphone that goes away
def tone(f, sr, s=1.0): return np.sin(2 * np.pi * f * np.arange(int(s * sr)) / sr).astype(np.float32)
def db(x): x = x[x.size // 8: -x.size // 8]; return 20 * np.log10(float(np.sqrt(np.mean(x ** 2))) * np.sqrt(2) + 1e-12)
for src in (48000, 44100, 24000):
    keep_db, fold_db = db(W.resample(tone(3000, src), src)), db(W.resample(tone(10000, src), src))
    check(f"{src} Hz to 16 kHz: speech kept, what would fold back over it removed", abs(keep_db) < 0.5 and fold_db < -55, (round(keep_db, 2), round(fold_db, 1)))
    x = rng.normal(0, 0.1, src * 2 + 123).astype(np.float32); one = W.resample(x, src)
    d = W.Downsampler(src); r2 = np.random.default_rng(5); i = 0; parts = []
    while i < x.size:
        n = int(r2.integers(1, 2000)); parts.append(d.push(x[i:i + n])); i += n
    parts.append(d.push(x[:0], last=True)); many = np.concatenate(parts)
    check(f"{src} Hz: block by block gives what one go gives, and the right length", many.size == one.size == int(round(x.size * 16000 / src)) and float(np.max(np.abs(many - one))) < 1e-5, (many.size, one.size))
imp = np.zeros(48000, np.float32); imp[24000] = 1.0
check("48 kHz to 16 kHz: nothing shifts in time", int(np.argmax(np.abs(W.resample(imp, 48000)))) == 8000)
check("16 kHz stays as it is; a slower microphone is stretched", np.array_equal(W.resample(a, 16000), a) and abs(W.resample(tone(300, 8000), 8000).size - 16000) <= 1)

class Feed:
    """Stand-in microphone at 48 kHz: voice until `voice_for` s from its start, then room noise."""
    def __init__(self, rec, voice_for, flag=None):
        self.rec, self.voice_for, self.flag, self.running, self.t0 = rec, voice_for, flag, True, time.monotonic()
        rec.rate, rec.active, rec.stream = 48000, True, self
        threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        n = 0
        while self.running:
            speaking = time.monotonic() - self.t0 < self.voice_for
            t = (n + np.arange(480)) / 48000; n += 480
            block = (0.08 * np.sin(2 * np.pi * 200 * t) if speaking else 0.001 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
            self.rec._callback(block.reshape(-1, 1), 480, None, self.flag); time.sleep(0.01)
    def stop(self): self.running = False
    def close(self): pass
class BlockFeed(Feed):
    """A Bluetooth microphone: its sound comes in blocks of 0.1 s."""
    def run(self):
        n = 0
        while self.running:
            t = (n + np.arange(4800)) / 48000; n += 4800
            self.rec._callback((0.08 * np.sin(2 * np.pi * 200 * t)).astype(np.float32).reshape(-1, 1), 4800, None, self.flag); time.sleep(0.1)
def end_take(voice_for, flag=None, feed=Feed):
    app = W.WhisperApp(W.merge(cfg, {"hotkey": {"min_seconds": 0.3}})); app.hud = Hud(); app.cleaner = None
    got = []; app.recorder.on_chunk = lambda pcm: got.append(pcm.size)
    feed(app.recorder, voice_for, flag); app.state = W.RECORDING; app.pressed_at = time.monotonic()
    time.sleep(0.5); logs.clear(); t0 = time.monotonic(); app._end(t0); dt = time.monotonic() - t0
    job = app.jobs.get_nowait()
    return app, dt, job, got
app, dt, job, got = end_take(0.25)
check("end of a take: the voice had stopped, so no waiting", dt < 0.12, round(dt, 3))
check("recorder: 48 kHz in, 16 kHz out, to the take and to the background chunks alike", abs(job[1].size - 0.5 * 16000) < 800 and sum(got) > 0 and abs(sum(got) - job[1].size) < 400 and max(got) <= 161, (job[1].size, sum(got), max(got)))
app, dt, job, got = end_take(0.62)
check("end of a take: let go in the middle of a word, so it listens until the voice stops", 0.15 < dt < 0.29 and job[1].size > 0.62 * 16000, (round(dt, 3), job[1].size))
app, dt, job, got = end_take(9.0)
check("end of a take: a voice that goes on is not waited for longer than the limit", W.TAIL_MAX_S <= dt < W.TAIL_MAX_S + 0.12, round(dt, 3))
app, dt, job, got = end_take(9.0, feed=BlockFeed)
check("end of a take: a voice that goes on is heard as one on a microphone with large blocks too", W.TAIL_MAX_S - 0.03 <= dt < W.TAIL_MAX_S + 0.15, round(dt, 3))
app, dt, job, got = end_take(0.25, flag="input overflow")
check("recorder: sound the audio system dropped is counted", job[6]["glitches"] >= 40 and job[6]["lost"] is False, job[6])
app.engines = engines(hello); logs.clear(); typed.clear(); W.paste_text = lambda t, c: typed.append(t); W.can_type = lambda: True
app._process(spoken, 48000, None, "auto", job[6]); row = app.stats.rows()[-1]
check("dropped sound is in the log line and in the numbers", any("dropped sound" in l for l in logs) and row["glitches"] == job[6]["glitches"] and row["lost"] is False, (logs, row))
app = W.WhisperApp(cfg); app.hud = Hud(); app.cleaner = None; app.tap = None; app._trigger_held = lambda: True; app.menu = object()
feed = Feed(app.recorder, 9.0); app.state = W.RECORDING; app.state_since = app.pressed_at = time.monotonic(); app.thread.start(); app.processor.start()
app.engines = engines(hello); threading.Thread(target=app._watchdog, daemon=True).start(); time.sleep(0.5); logs.clear(); typed.clear()
feed.running = False; t0 = time.monotonic()   # the microphone goes away in the middle of the take
while app.state == W.RECORDING and time.monotonic() - t0 < 4: time.sleep(0.02)
dt = time.monotonic() - t0; time.sleep(0.6)
check("microphone gone in the middle of a take: the take is finished with what was heard, and it is said", W.MIC_LOST_S <= dt < W.MIC_LOST_S + 0.5 and any("stopped in the middle" in l for l in logs)
      and app.recorder.stale and ("flash", "missed") in app.hud.events and "microphone stopped" in app.hud.info.get("text", "").lower() and app.hud.info.get("action") == "Switch"
      and app.stats.rows()[-1].get("lost") is True, (round(dt, 2), logs, app.hud.events, typed))
app._stopping = True; app._wake.set()

# 19. what the code review found
store.DATA_DIR = Path(tempfile.mkdtemp()); pend = store.DATA_DIR / "pending"
def fresh_app(**kw):
    app = W.WhisperApp(W.merge(cfg, kw)); app.hud = Hud(); app.cleaner = None; return app
# one bad leftover costs only itself
app = fresh_app()
for i in range(4): app.pending.save(spoken, "en"); time.sleep(0.003)
l1 = app.pending.leftovers(); app.pending.load(l1[0])           # ... and Whisper dies on the first one
l2 = fresh_app().pending.leftovers()
check("leftovers: a take that kills Whisper costs only itself", len(l1) == 4 and len(l2) == 3 and l2 == l1[1:] and len(list(pend.glob("*"))) == 3, (len(l1), len(l2)))
# no engine works: an error, the sound is kept, and it is said
class Broken:
    def transcribe_timed(self, audio): raise RuntimeError("metal error")
e = W.Engines(cfg); e.parakeet = Broken(); e.scribe = None; e.whisper = type("NoW", (), {"available": lambda self: False})()
try: e.listen(spoken, "auto"); raised = False
except RuntimeError as exc: raised = "no speech engine worked" in str(exc)
check("no engine worked: that is an error, not 'nothing was said'", raised)
e0 = W.Engines(cfg); e0.parakeet = None; e0.scribe = None; e0.whisper = type("NoW", (), {"available": lambda self: False})()
try: e0.listen(spoken, "auto"); raised = False
except RuntimeError as exc: raised = "no speech engine" in str(exc)
check("no engine at all: an error too, not 'nothing was said'", raised)
for f in pend.glob("*"): f.unlink()
app = fresh_app(); app.engines = e0; left = [app.pending.save(spoken, "en") for _ in range(3) if not time.sleep(0.003)]; logs.clear()
for path in app.pending.leftovers(): app._recover([path])
check("no engine at all: takes left over from an earlier run stay for the next start", len(list(pend.glob("*.npy"))) == 3 and not list(pend.glob("*-retry*")), [f.name for f in pend.glob("*")])
for f in pend.glob("*"): f.unlink()
class Piecewise:
    def __init__(self): self.n = 0
    def transcribe_timed(self, audio):
        self.n += 1
        if self.n == 2: raise RuntimeError("metal error")
        return "Words of this piece.", [(0.5, 20.0)]
long_take = np.concatenate([np.concatenate((voice(24.0), noise(1.0))) for _ in range(3)])
e3 = W.Engines(cfg); e3.parakeet = Piecewise(); e3.scribe = None; e3.whisper = type("NoW", (), {"available": lambda self: False})(); logs.clear()
text, done = e3.listen(long_take, "en")
check("long take: a piece no engine could read costs only itself", text.count("Words of this piece.") == 2 and done is False and any("1 of 3 pieces" in l for l in logs), (text, done, list(logs)))
for f in pend.glob("*"): f.unlink()
app = fresh_app(); app.engines = e; kept = app.pending.save(spoken, "en"); logs.clear()
app.jobs.put(("take", spoken, 48000, None, "auto", kept, {})); app.processor.start(); time.sleep(0.5)
check("no engine worked: error sound, a word on the island, and the recording stays for the next start", kept.exists() and any("Basso" in l for l in logs)
      and "recording is kept" in app.hud.info.get("text", "") and not any("nothing transcribed" in l for l in logs), (logs, app.hud.info))
app2 = fresh_app(); app2.engines = e; logs.clear(); app2._recover(app2.pending.leftovers())
check("recovery: no engine works then either, so the take waits for another start", len(app2.pending.leftovers()) == 1 and any("it is kept" in l for l in logs), logs)
app3 = fresh_app(); app3.engines = engines(hello); app3.history.enabled = False; app3._recover(app3.pending.leftovers())
check("recovery with the history switched off: still kept, and only then called recovered", [i["text"] for i in app3.history.items()] == ["Hello there."]
      and "Recovered 1 dictation" in app3.hud.info.get("text", "") and not list(pend.glob("*")), (app3.history.items(), app3.hud.info))
app = fresh_app(); app.engines = engines([("", []), ("", []), ("", [])]); kept = app.pending.save(spoken, "en")
check("speech that no engine could read: the sound is kept", app._process(spoken, 48000, None, "auto") is False)
app.pending.done(kept)
# stopping in the middle of a take
class MidRec(FakeRec):
    stream = object()
    def stop(self, wait=True): self.stopped += 1; self.stream = None; return spoken
    def free(self): return self.stream is None
for how in ("cleanup", "restart"):
    app = fresh_app(); app.recorder = MidRec(); app.state = W.RECORDING; app.engines = Eng(); app.engines.language = "nl"; app._force_exit = lambda d, c: None; logs.clear()
    app._cleanup() if how == "cleanup" else app._restart("test")
    files = list(pend.glob("*.npy"))
    check(f"{how} in the middle of a take: what was said is kept for the next start", len(files) == 1 and files[0].stem.endswith("-nl") and app.recorder.stopped == 1 and any("kept for the next start" in l for l in logs), (files, logs))
    for f in files: f.unlink()
def no_room(*a, **k): raise OSError("no room for one more program")
kept_notify = W.notify; W.notify = no_room
app = fresh_app(); app.recorder = MidRec(); app.state = W.RECORDING; app.engines = Eng(); app.engines.language = "en"; ends = []; app._force_exit = lambda d, c: ends.append(c)
app._restart("test"); W.notify = kept_notify; files = list(pend.glob("*.npy"))
check("restart when even the notification fails: the take is kept first, and Whisper still restarts", len(files) == 1 and ends == [3], (files, ends))
for f in files: f.unlink()
# Quit in the very moment a take ends: it waits for that take's safety copy
class LastMoment(MidRec):
    def stop(self, wait=True): time.sleep(0.15); return MidRec.stop(self, wait)
app = fresh_app(hotkey={"min_seconds": 0.3}); app.recorder = LastMoment(); app.recorder.voiced = lambda within: False; app.recorder.glitches = 0
app.state = W.RECORDING; app.pressed_at = time.monotonic() - 2.0; app.engines = Eng(); app.engines.language = "en"
ender = threading.Thread(target=app._end, args=(time.monotonic(),)); ender.start(); time.sleep(0.05); t0 = time.monotonic(); app._save_open_take(); waited = time.monotonic() - t0; ender.join()
files = list(pend.glob("*.npy"))
check("quit in the last moment of a take: it waits for the safety copy, and there is exactly one", len(files) == 1 and 0.05 < waited < 0.6 and app.recorder.stopped == 1, (files, round(waited, 3), app.recorder.stopped))
for f in files: f.unlink()
# a microphone that never opens
app = fresh_app(); app.tap = None; restarts = []; app._restart = lambda why: restarts.append(why)
app._starting = True; app._starting_since = time.monotonic() - W.MIC_OPEN_MAX_S - 1
threading.Thread(target=app._watchdog, daemon=True).start(); time.sleep(0.4); app._stopping = True; app._wake.set()
check("a microphone that never opens: Whisper starts afresh", any("did not open" in r for r in restarts), restarts)
realsd2 = W.sd; fsd = FakeSD(); W.sd = fsd; W.audio_devices = lambda: ((7,), (7, 9))
r = W.Recorder(); first = r.microphones(); fsd.devices.pop()
r.lock.acquire(); t0 = time.monotonic(); held = r.microphones(); dt = time.monotonic() - t0; r.lock.release()
check("menu: never waits for a microphone that is opening", held == first and dt < 0.4 and r.microphones()[0] == ["Built-in"], (held, round(dt, 2)))
W.sd, W.audio_devices = realsd2, real_devices
# half a character from the cloud
app = fresh_app(); app.engines = engines(hello); bad = "Half an emoji \ud83d here."
app.history.add(bad); app.history.add("And a normal one after it.")
check("half a character: taken out, and it never blocks the dictations after it", [i["text"] for i in app.history.items()][:2] == ["And a normal one after it.", "Half an emoji  here."]
      and "Half an emoji" in (store.DATA_DIR / "history.json").read_text())
class Emoji:
    def fix(self, text, language=None): return "Hello there \ud83d."
typed.clear(); app.cleaner = Emoji(); app.cfg["cleanup"]["skip_short_takes"] = False; app._process(spoken, 48000, None, "en")
check("half a character from the fixer: what is typed is whole", typed == ["Hello there ."], typed)
app.history.add = lambda *a, **k: 1 / 0; typed.clear(); app.cleaner = None; app.engines = engines(hello); app._process(spoken, 48000, None, "en")
check("a history that fails never stands between a take and its typing", typed == ["Hello there."], typed)
# a fix that only got the scraps of the time
app = fresh_app(); app.cleaner = Slow(1.0); out = app._fix("hello world this is a test", "en", limit=0.4)
check("fix squeezed by the Dutch redo: typed as heard, and the fixer is not sent to rest", out == "hello world this is a test" and app._fix_misses == 0 and app._fix_off_until == 0.0, (app._fix_misses, app._fix_off_until))
time.sleep(0.8)
# old logs and notes; clearing; clips follow the history switch
old_log = Path(tempfile.mkdtemp()) / "whisper.log"
old_lines = [
    "12-25 10:00:01 [whisper] 1.17s (stt 0.74 + fix 0.33)  This is what I said yesterday.",
    "[whisper] 0.90s (stt 0.50 + fix 0.40) [3 chunks] [some speech may be missing]  Older line without a time stamp.",
    "12-25 10:00:01 [whisper] heard: this is what i said yesterday",
    "12-25 10:00:02 [whisper] parakeet: dit is een nederlandse zin",
    "12-25 10:00:03 [whisper] cleanup rejected: 'Something else entirely'",
    "12-25 10:00:03 [whisper] groq rejected: 'Another thing'",
    "12-25 10:00:04 [whisper] ignored noise ('Thank you.')",
    "12-25 10:00:05 [whisper] 0.50s (stt 0.50 + fix 0.00)  ok",
]
safe_lines = [
    "12-27 10:00:01 [whisper] 1.02s (stt 0.61 + fix 0.30)  18 words",
    "12-25 10:00:00 [whisper] parakeet: ggml-parakeet-tdt-0.6b-v3-q8_0.bin loaded on GPU in 0.31s",
    "12-25 10:00:00 [whisper] parakeet: word-time check failed (x); the skipped-speech check is off",
    "12-25 10:00:00 [whisper] ready — hold Right Option and talk",
    "ggml_metal_device_init: GPU name:   Apple M4",
    "12-25 10:00:09 [whisper] cleanup rejected (12 words in, 3 out)",
]
before = "\n".join(old_lines + safe_lines) + "\n"; old_log.write_text(before)
n, reached = W.scrub_log(old_log); after = old_log.read_text(); again, _ = W.scrub_log(old_log)
check("old log: what was dictated is gone, line for line, and the file keeps its size", n == len(old_lines) and len(after.encode()) == len(before.encode())
      and not any(w in after for w in ("yesterday", "Older line", "nederlandse", "Something else", "Another thing", "Thank you", "  ok"))
      and "(stt 0.74 + fix 0.33)  6 words" in after and "[3 chunks] [some speech may be missing]  6 words" in after and again == 0
      and "ignored noise (2 words     )" in after, (n, again, after))
check("old log: every line that held no dictation is untouched", all(l in after.splitlines() for l in safe_lines) and reached == len(before.encode()), reached)
# a dictation of several lines; an error report under a dictation; an older version that ran in between
more = ["12-26 09:00:00 [whisper] 2.00s (stt 0.50 + fix 1.50)  Shopping list:", "- eggs for mum", "and the secret plan", "",
        "12-26 09:00:05 [whisper] listening…", "not text: a line under a line without text stays",
        "12-26 09:00:06 [whisper] heard: one more thing", "Traceback (most recent call last):", '  File "whisper.py", line 1, in run', "    code()", "ValueError: kept as it is"]
with open(old_log, "a") as fh: fh.write("\n".join(more) + "\nhalf a line still being writ")
size = old_log.stat().st_size; n2, reached2 = W.scrub_log(old_log, reached); after = old_log.read_text()
check("old log: the further lines of a dictation are blanked too, an error report and other lines are not", n2 == 4 and old_log.stat().st_size == size
      and not any(w in after for w in ("Shopping", "eggs", "secret plan", "one more thing"))
      and all(l in after.splitlines() for l in ("not text: a line under a line without text stays", "Traceback (most recent call last):", "    code()", "ValueError: kept as it is"))
      and after.endswith("half a line still being writ") and reached2 == size - len("half a line still being writ"), (n2, reached2, size, after[-420:]))
check("old log: only what is new since the last time is looked at", W.scrub_log(old_log, reached2) == (0, reached2) and W.scrub_log(old_log, size + 999)[1] == reached2)
real_clips = W.CLIPS_DIR; W.CLIPS_DIR = Path(tempfile.mkdtemp())
(W.CLIPS_DIR / "20261225-100000.json").write_text('{"text": "what I said", "language": "en"}'); (W.CLIPS_DIR / "20261225-100000-raw.wav").write_bytes(b"x")
(W.CLIPS_DIR / "20261225-100001.json").write_text('{"text": "damaged, cut off he'); (W.CLIPS_DIR / "20261225-100002.json").write_text('{"text": "the one after the damaged one"}')
home = Path(tempfile.mkdtemp()); (home / "Library" / "Logs").mkdir(parents=True); home_log = home / "Library" / "Logs" / "whisper.log"
home_log.write_text("12-25 10:00:01 [whisper] heard: first run of an old version\n")
real_home = Path.home; Path.home = staticmethod(lambda: home); W.save_state(scrubbed=True); logs.clear(); W.scrub_old_text()
note = __import__("json").loads((W.CLIPS_DIR / "20261225-100000.json").read_text())
check("old notes beside recordings: the text becomes a word count, also after a damaged note", note == {"language": "en", "words": 3}
      and not (W.CLIPS_DIR / "20261225-100001.json").exists() and "damaged" not in (W.CLIPS_DIR / "20261225-100002.json").read_text()
      and any("1 log lines, 3 notes" in l for l in logs) and "first run" not in home_log.read_text(), (note, logs))
with open(home_log, "a") as fh: fh.write("12-27 10:00:01 [whisper] heard: an older version ran again and wrote this\n")
logs.clear(); W.scrub_old_text(); first = list(logs); logs.clear(); W.scrub_old_text()
check("old text: looked for again at every start, so a step back to an older version leaves nothing behind", any("1 log lines, 0 notes" in l for l in first) and not logs
      and "wrote this" not in home_log.read_text() and W.load_state()["scrubbed_to"][str(home_log)] == home_log.stat().st_size, (first, logs))
Path.home = real_home
app = fresh_app(); app.history.add("Something to forget."); unread = app.pending.save(spoken, "en"); working = app.pending.save(spoken, "nl"); app._in_flight.add(working)
app.clear_history()
check("clear recent dictations: the texts and the recordings beside them are gone, and takes that could not be read", app.history.items() == [] and list(W.CLIPS_DIR.iterdir()) == []
      and not unread.exists() and working.exists(), (unread.exists(), working.exists()))
app.pending.done(working)
clips = []; real_keep = W.keep_clip; W.keep_clip = lambda *a, **k: clips.append(1)
app = fresh_app(); app.engines = engines(hello); app._process(spoken, 48000, None, "en"); time.sleep(0.1); n1 = len(clips)
app.history.enabled = False; app.engines = engines(hello); app._process(spoken, 48000, None, "en"); time.sleep(0.1)
check("history switched off: no recording is kept either", n1 == 1 and len(clips) == 1, (n1, len(clips)))
W.keep_clip = real_keep; W.CLIPS_DIR = real_clips
W.LOG_TO_FILE = True; buf = io.StringIO(); app = fresh_app(output={"paste": False}); app.engines = engines(hello)
with contextlib.redirect_stdout(buf): app._process(spoken, 48000, None, "en")
check("typing switched off while the output is the log file: the text is not printed there", buf.getvalue() == "", buf.getvalue()); W.LOG_TO_FILE = False
# health and the fixer's start
realQ, real_can = W.Quartz, W.can_type
W.Quartz = type("Q", (), {"CGEventTapIsEnabled": staticmethod(lambda tap: True)}); W.can_type = lambda: True
app = fresh_app(); app.tap = "on"; app.engines.parakeet = None; app.engines.scribe = None; app.engines.whisper = type("NoW", (), {"available": lambda self: False, "stop_server": lambda self: None})()
check("health: no speech engine is not 'all checks passed'", app.health()[0] is False and "speech engine" in app.health()[1], app.health())
W.Quartz, W.can_type = realQ, real_can
loads = []
def slow_init(): loads.append(1); time.sleep(0.3); return Fixer()
app = fresh_app(); app._init_cleaner = slow_init
for _ in range(3): app.set_switch("fix", True)          # clicked on, and on again, while it is still loading
time.sleep(0.8)
check("grammar fixer: loaded once, however often the switch is clicked meanwhile", loads == [1] and app.cleaner is not None, loads)
app = fresh_app(); lf = Fixer(); app._local_fixer = lf; app.engines = Eng(); app._cleanup()
check("the end while the fixer is still loading: its server is stopped too", lf.stopped == 1, lf.stopped)

# no program is started while a microphone is closing (or, at the start, open)
import subprocess as sp
ran = []; real_run, real_ff, real_closing = sp.run, W.find_ffmpeg, W._mic_closing
sp.run = lambda cmd, **k: ran.append(cmd[0]) or type("P", (), {"returncode": 0, "stdout": b"OggS"})()
W.find_ffmpeg = lambda: "/x/ffmpeg"
W._mic_closing = lambda: True; t0 = time.monotonic(); kind1 = W.encode_opus(spoken[:16000])[1]; waited = time.monotonic() - t0
W._mic_closing = lambda: False; kind2 = W.encode_opus(spoken[:16000])[1]
check("cloud engine: its compressor is not started while the microphone closes (plain sound goes instead)", kind1 == "clip.wav" and 0.25 < waited < 0.6 and kind2 == "clip.ogg" and ran == ["/x/ffmpeg"], (kind1, round(waited, 2), kind2, ran))
sp.run, W.find_ffmpeg, W._mic_closing = real_run, real_ff, real_closing
import parakeet as PK
said = []; pk = PK.Parakeet(Path("/nowhere/model.bin"), log=lambda m: said.append(m)); pk._test_phrase = lambda voice: said.append("say") or None
pk.mic_free = lambda: False; r1 = pk._times_work(); later = pk._timer is not None; pk._timer.cancel()
check("speech engine's own test phrase: not made while someone is dictating, tried again later", r1 is False and later and "say" not in said and any("dictating" in m for m in said), said)
r = W.Recorder(); done = threading.Event(); r.closing = done
check("microphone: 'closing' is told apart from 'free'", r.closing_now() and not r.free() and (done.set() or True) and not r.closing_now() and r.free())

print("\nALL PASS" if ok else "\nSOME FAILED")

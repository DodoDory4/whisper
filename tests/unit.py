"""Checks of the logic with fake engines and fake macOS modules: runs anywhere, no Mac needed.

    python tests/unit.py            (needs numpy)
"""
import sys, time, threading
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "stubs")); sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent))
import numpy as np
import whisper as W
SR = 16000
logs = []
W.log = lambda m: logs.append(m)
real_play = W.play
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
    def flash(self, m, s): self.events.append(("flash", m))
import io, contextlib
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
check("process: can type -> typed, no flash", typed == ["Hello there."] and not app.hud.events and not any("<sound" in l for l in lg), (typed, lg))

# 7. _begin: the pill is only red when the microphone delivers sound
class FakeRec:
    def __init__(self, live_after=None, open_takes=0.0):
        self.live = threading.Event(); self.live_after = live_after; self.open_takes = open_takes; self.rate = 48000
        self.on_chunk = None; self.stale = False; self.stopped = 0; self.started = 0; self.level = 0.0; self.wedged = False; self.device = "fake"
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
os.environ["PATH"] = old_path; W._player = None

print("\nALL PASS" if ok else "\nSOME FAILED")

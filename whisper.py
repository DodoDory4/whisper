#!/usr/bin/env python3
"""
Whisper — instant hold-to-talk dictation for macOS.

    STT     : Local Parakeet TDT 0.6B v3 (Metal GPU, ~0.1s) or Opus-compressed ElevenLabs Scribe.
              Every result is checked against the audio; skipped speech is redone (see Engines.listen)
    Chunker : Transcribes completed pauses in the background during long takes (no length limit)
    Cleanup : Groq qwen/qwen3.8-27b (~0.25s, reasoning off), Claude Haiku fallback
    Output  : Direct HID typing (never touches clipboard)

Usage:
    ./whisper                 run the dictation daemon (hold Right Option to talk)
    ./whisper --doctor        check permissions / model / microphone
    ./whisper --file a.wav    transcribe an audio file instead of the mic
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import uuid
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import sounddevice as sd
import Quartz

import store
from CoreFoundation import (
    CFRunLoopAddSource,
    CFRunLoopGetCurrent,
    CFRunLoopRun,
    CFRunLoopStop,
    kCFRunLoopCommonModes,
)

try:
    from objc import autorelease_pool
except ImportError:  # the checks that run without a Mac
    from contextlib import nullcontext as autorelease_pool

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.toml"
STATE_PATH = ROOT / ".whisper-state.json"
LANGUAGES = {"auto": "Auto (English / Nederlands)", "en": "English", "nl": "Nederlands"}
TARGET_SAMPLE_RATE = 16000
VERSION = "3.0"

SOUND_START = "/System/Library/Sounds/Tink.aiff"
SOUND_STOP = "/System/Library/Sounds/Pop.aiff"
SOUND_ERROR = "/System/Library/Sounds/Basso.aiff"
SOUND_MISSED = "/System/Library/Sounds/Funk.aiff"  # a take ended with nothing typed

KEY_ESC = 53
MODIFIER_TRIGGERS = {
    "right_option": (61, "kCGEventFlagMaskAlternate"),
    "left_option": (58, "kCGEventFlagMaskAlternate"),
    "right_command": (54, "kCGEventFlagMaskCommand"),
    "right_control": (62, "kCGEventFlagMaskControl"),
    "fn": (63, "kCGEventFlagMaskSecondaryFn"),
}
KEY_TRIGGERS = {"f13": 105, "f14": 107, "f15": 113, "f16": 106, "f17": 64, "f18": 79, "f19": 80}
TRIGGER_TITLES = {"right_option": "Right Option", "left_option": "Left Option", "right_command": "Right Command",
                  "right_control": "Right Control", "fn": "Fn (Globe)", **{key: key.upper() for key in KEY_TRIGGERS}}

WATCHDOG_POLL_S = 0.15
WATCHDOG_IDLE_S = 5.0     # between its checks while nothing is going on (a key press wakes it at once)
MAIN_STUCK_S = 30.0       # the main thread (island, menu) not answering for this long: restart
MAX_RECORD_S = 180
OWN_EVENT = 0x4D524D52
MAX_BUSY_S = 60
MIC_CLOSE_TIMEOUT_S = 1.5
MIC_HALT_WAIT_S = 0.15    # longest a take's end waits for the microphone's audio thread to go quiet
MIC_REOPEN_WAIT_S = 6.5   # macOS gives up on a stalled stop after 5 s; a close that outlasts that is stuck
MIC_LIVE_WAIT_S = 5.0   # longest the pill stays dim, waiting for a freshly opened microphone's first sound
MIC_DEAD_S = 2.0        # open this long without any sound: dead (Bluetooth can take over a second to start)
MIC_LOST_S = 1.5        # in the middle of a take, this long without a call from the microphone: it is gone
MIC_OPEN_MAX_S = 20.0   # a microphone that takes longer than this to open never will (start afresh)
LOG_TO_FILE = False     # main() sets it when the output goes to the log file: then no dictated word is printed
TAIL_MAX_S = 0.3        # longest a take goes on after the key is let go in the middle of a word
TAIL_QUIET_S = 0.08     # this long without a voice: the word is over

DEFAULTS = {
    "model": {
        "engine": "parakeet",  # "parakeet" | "elevenlabs" | "local"
        "per_language_engine": {},  # e.g. { nl = "elevenlabs" } if desired
        "parakeet_path": "models/ggml-parakeet-tdt-0.6b-v3-q8_0.bin",
        "path": "models/ggml-large-v3-turbo-q5_0.bin",
        "keep_loaded": True,
        "per_language": {"nl": "models/ggml-large-v3-turbo-q5_0.bin"},
        "language": "auto",
        "threads": 4,
        "dictionary": [],
        "scribe_model": "scribe_v2",
        "dutch_engine": "elevenlabs",  # redo Dutch takes on Scribe (more accurate Dutch); "" = Parakeet only
        "live_chunking": True,       # transcribe pauses in the background during long takes
        "chunk_min_seconds": 15.0,   # min buffered audio before cutting on a pause (shorter takes
                                     # go through in one piece: fast enough, and nothing gets cut)
        "chunk_pause_seconds": 0.45, # silence duration that triggers a background chunk
        "chunk_max_seconds": 30.0,   # hard max segment length (cut at quietest dip)
    },
    "cleanup": {
        "enabled": True,
        "model": "models/qwen2.5-3b-instruct-q4_k_m.gguf",
        "engine": "groq",
        "groq_model": "qwen/qwen3.8-27b",
        "claude_model": "claude-haiku-5-5",
        "skip_short_takes": True,
        "skip_words": 6,
    },
    "hotkey": {
        "trigger": "right_option",
        "min_seconds": 0.3,
    },
    "output": {
        "paste": True,
        "method": "type",
        "trailing_space": True,
        "restore_clipboard": True,
        "type_delay_ms": 3.0,
    },
    "ui": {
        "sounds": True,
        "notifications": True,
        "hud": True,
    },
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(f"{time.strftime('%m-%d %H:%M:%S')} [whisper] {msg}", flush=True)


def merge(base: dict, override: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key].update(value)
        else:
            out[key] = value
    return out


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = merge(DEFAULTS, {})
    # config.local.toml (not in git) holds this Mac's own overrides, so updates never clash with it.
    for p in (path, path.with_name("config.local.toml")):
        if p.exists():
            with p.open("rb") as fh:
                cfg = merge(cfg, tomllib.load(fh))
    return cfg


_player = None  # a waiting shell that starts our small programs for us: sounds, notifications, a settings pane
_player_lock = threading.Lock()
_HELPER = r"""while IFS= read -r kind && IFS= read -r a && IFS= read -r b; do
  case "$kind" in
    play) (afplay "$a" </dev/null >/dev/null 2>&1 &) ;;
    note) (osascript -e 'on run argv' -e 'display notification (item 1 of argv) with title (item 2 of argv)' -e 'end run' "$a" "$b" </dev/null >/dev/null 2>&1 &) ;;
    open) (open "$a" </dev/null >/dev/null 2>&1 &) ;;
  esac
done"""


def helper(kind: str = "", a: str = "", b: str = "") -> bool:
    """Have the waiting helper start a small program: play a sound, show a notification, open a
    settings pane. No kind: only get the helper ready. The program is started by a shell that is
    already waiting, never by Whisper itself: starting a program holds up all our threads for
    some 6 ms (measured), the microphone's audio thread too. That cost a bit of every recording,
    and when it hit the moment the microphone was stopping, macOS stalled the stop for 5 s.
    Never raises; False when the helper could not be asked."""
    global _player
    with _player_lock:
        try:
            if _player is None or _player.poll() is not None:
                _player = subprocess.Popen(["/bin/sh", "-c", _HELPER], stdin=subprocess.PIPE,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if kind:
                lines = "".join(str(x).replace("\n", " ").replace("\r", " ") + "\n" for x in (kind, a, b))
                os.write(_player.stdin.fileno(), lines.encode())
            return True
        except Exception:  # noqa: BLE001
            _player = None
            return False


def play(cfg: dict, sound: str) -> None:
    """Play a sound; "" only gets the helper ready. Never raises: a sound must not break a take."""
    if not cfg["ui"]["sounds"]:
        return
    if not helper("play" if sound else "", sound) and sound:
        try:
            subprocess.Popen(["afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:  # noqa: BLE001
            pass


def notify(title: str, message: str, cfg: dict | None = None) -> None:
    """A macOS notification. Never raises: it is often the last thing said before a restart."""
    if cfg is not None and not cfg["ui"]["notifications"]:
        return
    try:
        if not helper("note", message, title):
            subprocess.Popen(["osascript", "-e", "on run argv", "-e", "display notification (item 1 of argv) with title (item 2 of argv)",
                              "-e", "end run", message, title], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        pass


def open_settings(pane: str) -> None:
    urls = {
        "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
        "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "input": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
    }
    try:
        if not helper("open", urls[pane]):
            subprocess.run(["open", urls[pane]], check=False)
    except Exception:  # noqa: BLE001
        pass


def find_whisper_cli() -> str | None:
    for name in ("whisper-cli", "whisper-cpp", "main"):
        path = shutil.which(name)
        if path:
            return path
    for candidate in ("/opt/homebrew/bin/whisper-cli", "/usr/local/bin/whisper-cli"):
        if Path(candidate).exists():
            return candidate
    return None


def find_ffmpeg() -> str | None:
    path = shutil.which("ffmpeg")
    if path:
        return path
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).exists():
            return candidate
    return None


_FLAG_CACHE: set[str] = set()


def supported_flags(binary: str) -> set[str]:
    global _FLAG_CACHE
    if _FLAG_CACHE:
        return _FLAG_CACHE
    try:
        done = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=10)
        _FLAG_CACHE = set(re.findall(r"--[a-z0-9-]+", done.stdout + done.stderr))
    except Exception:  # noqa: BLE001
        _FLAG_CACHE = set()
    return _FLAG_CACHE


def _lowpass(src_rate: int, dst_rate: int) -> np.ndarray:
    """A low-pass filter for sound at src_rate that keeps what a dst_rate recording can hold:
    flat up to 0.85 of half the new rate (6.8 kHz for 16 kHz), 60 dB down from 1.05 of it."""
    half = int(round(18.4 * src_rate / dst_rate))
    n = np.arange(-half, half + 1)
    cut = 0.475 * dst_rate / src_rate  # the middle of the slope, as a share of the old rate
    h = 2 * cut * np.sinc(2 * cut * n) * np.kaiser(2 * half + 1, 5.65)
    return (h / h.sum()).astype(np.float32)


class Downsampler:
    """Brings sound down to 16 kHz as it arrives, block by block, with the same result as doing
    it in one go. What a 16 kHz recording cannot hold is filtered out first: left in, it folds
    back over the speech as noise (taking every third sample of 48 kHz, as before, did that)."""

    def __init__(self, src_rate: int, dst_rate: int = TARGET_SAMPLE_RATE):
        self.src, self.dst = int(src_rate), int(dst_rate)
        self.step = self.src / self.dst
        self.whole = self.src % self.dst == 0
        self.k = 0        # the next sample to hand out
        self.seen = 0     # samples taken in so far
        if self.src > self.dst:
            self.h = _lowpass(self.src, self.dst)
            self.half = (self.h.size - 1) // 2
        else:  # nothing to filter out (the same rate, or a slower microphone)
            self.h, self.half = None, 0
        self.buf = np.zeros(self.half, dtype=np.float32)  # sound not used up yet; before the first sample: silence
        self.base = -self.half                            # where buf[0] is in the whole stream

    def push(self, block, last: bool = False) -> np.ndarray:
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        self.seen += block.size
        if self.src == self.dst:
            return block.copy()
        pad = np.zeros(self.half + 1, dtype=np.float32) if last else block[:0]  # after the last sample: silence
        buf = np.concatenate((self.buf, block, pad))
        have = self.base + buf.size  # one past the newest sample
        # Sample k sits at k*step in the old stream. It needs the old samples around that point
        # (and, when it falls between two of them, the one after as well).
        reach = self.half + (0 if self.whole else 1)
        end = int(np.floor((have - 1 - reach) / self.step)) + 1
        if last:
            end = min(end, max(1, int(round(self.seen * self.dst / self.src))))
        if end <= self.k:
            self.buf = buf
            return np.zeros(0, dtype=np.float32)
        at = np.arange(self.k, end) * self.step
        whole = np.floor(at).astype(np.int64)
        start = whole - self.half - self.base  # where each sample's stretch of old sound begins in buf
        if self.h is None:
            y0, y1 = buf[start], buf[np.minimum(start + 1, buf.size - 1)]
        else:
            windows = np.lib.stride_tricks.sliding_window_view(buf, self.h.size)
            y0 = windows[start] @ self.h
            y1 = None if self.whole else windows[start + 1] @ self.h
        out = y0 if self.whole else y0 + (at - whole).astype(np.float32) * (y1 - y0)
        self.k = end
        keep = max(0, min(int(np.floor(end * self.step)) - self.half - self.base, buf.size))
        self.buf, self.base = buf[keep:], self.base + keep
        return out.astype(np.float32, copy=False)


def resample(samples: np.ndarray, src_rate: int, dst_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate or samples.size == 0:
        return samples
    down = Downsampler(src_rate, dst_rate)
    step = int(src_rate)  # a second at a time keeps the working memory small
    parts = [down.push(samples[i:i + step]) for i in range(0, samples.size, step)]
    parts.append(down.push(samples[:0], last=True))
    return np.concatenate(parts)


def write_wav(path: Path, samples: np.ndarray, rate: int = TARGET_SAMPLE_RATE) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(pcm.tobytes())


def wav_bytes(samples: np.ndarray, rate: int = TARGET_SAMPLE_RATE) -> bytes:
    import io
    buf = io.BytesIO()
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(buf, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(pcm.tobytes())
    return buf.getvalue()


_mic_closing = None  # set by the app: is a microphone open, being opened or being closed right now?


def mic_settled(wait: float) -> bool:
    """Starting a program while macOS closes the microphone has stalled that close for 5 s
    (measured), and while one is open it costs a bit of the recording. True as soon as no
    microphone is in use; False if one still is after `wait` s."""
    end = time.monotonic() + wait
    while _mic_closing is not None and _mic_closing():
        if time.monotonic() >= end:
            return False
        time.sleep(0.01)
    return True


def encode_opus(samples: np.ndarray, rate: int = TARGET_SAMPLE_RATE) -> tuple[bytes, str, str]:
    """Compress float32 mono PCM to 16 kbps Ogg/Opus (~16x smaller than WAV). The compressor is a
    program of its own, so it waits for a closing microphone; if that takes long, plain WAV goes."""
    ffmpeg = find_ffmpeg()
    if ffmpeg and mic_settled(0.3):
        try:
            raw = np.ascontiguousarray(samples, dtype="<f4").tobytes()
            proc = subprocess.run(
                [
                    ffmpeg, "-v", "error",
                    "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
                    "-c:a", "libopus", "-b:a", "16k", "-application", "voip",
                    "-f", "ogg", "pipe:1",
                ],
                input=raw,
                capture_output=True,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout, "clip.ogg", "audio/ogg"
        except Exception:  # noqa: BLE001 - fall back to WAV
            pass
    return wav_bytes(samples, rate), "clip.wav", "audio/wav"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as fh:
        rate = fh.getframerate()
        channels = fh.getnchannels()
        width = fh.getsampwidth()
        raw = fh.readframes(fh.getnframes())
    if width != 2:
        raise SystemExit(f"{path}: only 16-bit PCM wav is supported")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def clean_transcript(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            continue
        if "whisper_" in line or "ggml_" in line:
            continue
        lines.append(line)
    text = re.sub(r"\s+", " ", " ".join(lines)).strip().strip('"')
    if not re.search(r"[0-9A-Za-zÀ-ÿ]", text):
        return ""
    return text


TRIM_START_S = 0.04
TRIM_END_S = 0.05  # the click of letting go of the key
FRAME = TARGET_SAMPLE_RATE // 50  # 20 ms
MIN_PEAK = 0.004
MIN_RMS = 0.001
DEAD_MIC_PEAK = 0.001  # below this the microphone is muted, at volume zero or the wrong one
SHORT_TAKE_S = 2.0     # a take this short is looked at before any engine hears it: is there a voice in it?
VOICE_FRAMES = 4       # that many 20 ms frames of it ...
VOICE_SHARE = 0.10     # ... at a tenth of how loud this person's speech usually is on this microphone
VOICE_BAR = 0.012      # until that is known, on a MacBook's own microphone (taps: 0.015 for two frames at
                       # most; the softest real take: 0.035 for thirteen. Measured 27 Dec 2026)

# Parakeet skips words, sometimes the whole take, when speech starts or stops right at the edge of
# the audio. So every result is checked against the audio. A take that got no words, or whose
# speech was partly skipped, is decoded again with soft noise before and after it.
PAD_LADDER = ((0.0, 0.0), (0.5, 0.5), (1.0, 0.6), (0.3, 0.5))  # (before, after) seconds of noise per attempt
MISS_RETRY_S = 0.09  # no words at all: worth another try when the take holds this much clear voice (5 frames);
                     # with less, nothing was said, and trying again only makes it hear words in the start sound
MISS_EMPTY_S = 0.25  # no words at all is wrong when the take holds this much clear voice
MISS_GAP_S = 0.5     # a result is incomplete when this much clear voice has no words near it

# One decode of a long take loses whole sentences: clean up to 40 s, 16-25 words gone from 53 s on
# (measured on real takes, 24 Dec 2026). So longer audio is cut at pauses and heard piece by piece.
LONG_TAKE_S = 32.0
PIECE_S = 25.0

HALLUCINATIONS = {
    "thanks for watching", "thank you for watching", "please subscribe",
    "bedankt voor het kijken",
}


def has_audio(audio: np.ndarray) -> bool:
    """Reject only dead silence / muted mic; let Parakeet decide on noisy speech."""
    if audio.size < FRAME * 5:
        return False
    if float(np.max(np.abs(audio))) < MIN_PEAK:
        return False
    return float(np.sqrt(np.mean(np.square(audio)))) >= MIN_RMS


def voice_frames(audio: np.ndarray) -> np.ndarray:
    """Loudness of every 20 ms of the audio, without what lies below 150 Hz: a thump on the Mac's
    case or a rumble is no voice."""
    if audio.size < FRAME:
        return np.zeros(0, dtype=np.float32)
    n = 1 << (audio.size - 1).bit_length()  # a length the transform is quick at, whatever the take's
    spec = np.fft.rfft(audio.astype(np.float32, copy=False), n)
    spec[: int(150.0 * n / TARGET_SAMPLE_RATE) + 1] = 0
    return frame_rms(np.fft.irfft(spec, n)[: audio.size].astype(np.float32))


def speech_level(audio: np.ndarray) -> float:
    """How loud the speech in a take is (its louder frames): what a short take is measured against."""
    rms = voice_frames(audio[: 1 << 17])  # its first 8 seconds will do
    return float(np.percentile(rms, 95)) if rms.size else 0.0


def holds_voice(audio: np.ndarray, bar: float) -> bool:
    """Is there a voice in this short take? A tap of the key records only the start sound and the
    key itself, and the speech engine makes a word of that almost every time (42 of 44 silent
    pieces of real takes, measured 27 Dec 2026), which was then typed. A voice is at least
    VOICE_FRAMES frames at or above `bar`; the start sound manages two, and however loud the
    speakers are it dies away within a frame or two, so frames far below the loudest don't count."""
    rms = voice_frames(audio[int(TRIM_START_S * TARGET_SAMPLE_RATE): audio.size - int(TRIM_END_S * TARGET_SAMPLE_RATE)])
    if rms.size < VOICE_FRAMES:
        return False
    second = float(np.sort(rms)[-2])  # (the second loudest: one click is not the measure)
    return int(np.sum(rms >= max(bar, 0.25 * second))) >= VOICE_FRAMES


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if 0.0 < peak < 0.5:
        return (audio * (0.9 / peak)).astype(np.float32)
    return audio.astype(np.float32, copy=False)


def prepare_audio(audio: np.ndarray) -> np.ndarray | None:
    start = int(TRIM_START_S * TARGET_SAMPLE_RATE)
    end = audio.size - int(TRIM_END_S * TARGET_SAMPLE_RATE)
    if end - start < FRAME * 10:
        return None
    audio = audio[start:end]
    if not has_audio(audio):
        return None
    return normalize_audio(audio)


def frame_rms(audio: np.ndarray) -> np.ndarray:
    """Loudness of every 20 ms of the audio."""
    n = audio.size // FRAME
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt(np.mean(np.square(audio[: n * FRAME].reshape(n, FRAME)), axis=1))


def pad_with_noise(audio: np.ndarray, lead_s: float, tail_s: float) -> np.ndarray:
    """Fade the edges and put soft noise, as loud as the take's own background, before and after.
    Noise works far better than pure silence here (tested on real takes, 24 Dec 2026)."""
    rms = frame_rms(audio)
    level = 0.0005
    if rms.size:
        # The quietest moments of the take, but never louder than 3% of its speech: in a take that
        # is speech from edge to edge, "the quietest moments" are speech too.
        level = max(0.0003, min(float(np.percentile(rms, 5)), 0.03 * float(np.percentile(rms, 95))))
    audio = audio.astype(np.float32, copy=True)
    ramp_n = min(FRAME, audio.size // 4)
    if ramp_n > 0:
        ramp = np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
        audio[:ramp_n] *= ramp
        audio[-ramp_n:] *= ramp[::-1]
    rng = np.random.default_rng(int(lead_s * 1000))  # same noise every time: same take, same text
    lead = rng.normal(0.0, level, int(lead_s * TARGET_SAMPLE_RATE)).astype(np.float32)
    tail = rng.normal(0.0, level, int(tail_s * TARGET_SAMPLE_RATE)).astype(np.float32)
    return np.concatenate((lead, audio, tail))


def split_at_pauses(audio: np.ndarray, max_s: float = PIECE_S, search_s: float = 3.0) -> list[np.ndarray]:
    """Cut long audio into equal pieces of at most about max_s, each cut moved to the quietest
    quarter second within search_s of where it would fall."""
    count = int(np.ceil(audio.size / (max_s * TARGET_SAMPLE_RATE)))
    rms = frame_rms(audio)
    if count <= 1 or rms.size < 24:
        return [audio]
    quiet = np.convolve(rms, np.ones(12) / 12, mode="same")  # loudness of the 240 ms around each frame
    reach = int(search_s / 0.02)
    cuts = []
    for i in range(1, count):
        mid = audio.size * i // count // FRAME
        low, high = max(6, mid - reach), min(rms.size - 6, mid + reach)
        if high > low:
            cuts.append((low + int(np.argmin(quiet[low:high]))) * FRAME + FRAME // 2)
    return [piece for piece in np.split(audio, sorted(set(cuts))) if piece.size]


def unheard_speech(audio: np.ndarray, spans=None, offset: float = 0.0, level: float = 0.0) -> float:
    """Seconds of the longest stretch of clear voice that no transcribed word accounts for.
    spans: (start, end) time of each word piece the engine produced, in audio that had `offset`
    seconds put in front. Without spans: the longest stretch of clear voice in the take.
    level: how loud speech is in the take this audio is a piece of, so that a piece in which
    nothing is said (a breath, a creak) is not judged by its own loudest moment."""
    rms = frame_rms(audio)
    if rms.size == 0:
        return 0.0
    speech, floor = float(np.percentile(rms, 95)), float(np.percentile(rms, 5))
    if speech < 2.2 * floor:
        return 0.0  # one steady sound from start to end (a silent room, a hum, a fan): no voice
    # A piece counts as its own measure down to 30% of the take's speech level: softer speech
    # than the rest must still be noticed (measured: with the full level as the bar, a 3 s hole
    # in a piece at a quarter of the loudness went unseen).
    speech = max(speech, 0.3 * level)
    # Clear voice: near the take's own speech level and well above its quietest moments. Those
    # are speech themselves when the take is speech from edge to edge, hence the cap.
    loud = rms >= max(0.2 * speech, min(2.5 * floor, 0.5 * speech), 0.002)
    for start, end in spans or ():
        first = int((start - offset - 0.3) / 0.02)
        last = int((end - offset + 0.4) / 0.02) + 1
        loud[max(0, first):max(0, last)] = False
    best = run = gap = 0
    for hit in loud:
        if hit:
            run += 1 + (gap if run else 0)
            gap = 0
            best = max(best, run)
        elif run:
            gap += 1
            if gap > 5:  # a pause of more than 100 ms ends the stretch
                run = gap = 0
    return best * 0.02


_AX_LIB = None


def can_type() -> bool:
    """Typing needs the Accessibility permission; without it macOS silently drops our keystrokes."""
    global _AX_LIB
    try:
        if Quartz.CGPreflightPostEventAccess():
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        if _AX_LIB is None:
            import ctypes
            _AX_LIB = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
            _AX_LIB.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(_AX_LIB.AXIsProcessTrusted())
    except Exception:  # noqa: BLE001
        return True


EN_WORDS = set("""the a an and to of it you i that this for on with can what my me be are do have
just so not but they will how why please yes no okay ok your our there about from would should could
want need i'm it's don't""".split())
NL_WORDS = set("""de het een en ik je jij niet van dat die te op met voor zijn ben maar ook zo er wat kan
mee naar nog wel thuis hij zij heb hebt als dan om jou mijn ga gaan zal kun moet even hoe waarom
ja nee bent wil weet dus""".split())


def text_language(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    en = sum(w in EN_WORDS for w in words)
    nl = sum(w in NL_WORDS for w in words)
    if len(words) >= 3 and max(en, nl) / len(words) < 0.15:
        return "other"
    if en == nl:
        return None
    return "en" if en > nl else "nl"


def is_hallucination(text: str) -> bool:
    key = re.sub(r"[^a-z ]", "", text.lower()).strip()
    # Whisper's subtitle-credit hallucinations ("Ondertiteling door de Amara.org gemeenschap").
    # Match only those credits: real speech like "zet de ondertiteling eronder" must pass.
    if len(key.split()) <= 12 and (
        re.match(r"ondertitel\w* (door|ingevoegd)\b", key) or "amaraorg" in key.replace(" ", "")
    ):
        return True
    return key in HALLUCINATIONS


def ensure_microphone_access() -> None:
    try:
        import AVFoundation as AVF
    except ImportError:
        log("mic check skipped")
        return
    media = AVF.AVMediaTypeAudio
    status = AVF.AVCaptureDevice.authorizationStatusForMediaType_(media)
    names = {0: "not asked yet", 1: "restricted", 2: "denied", 3: "allowed"}
    log(f"microphone: {names.get(status, status)}")
    if status == 0:
        done = threading.Event()
        AVF.AVCaptureDevice.requestAccessForMediaType_completionHandler_(media, lambda ok: done.set())
        log("asked macOS for microphone access — click Allow")
    elif status in (1, 2):
        notify("Whisper can't hear you", "Turn on Whisper under Privacy & Security > Microphone.")
        open_settings("microphone")


CLIPS_DIR = ROOT / ".clips"


def keep_clip(sent_audio: np.ndarray | None, raw_audio: np.ndarray, mic_rate: int,
              text: str, language: str, device: str = "unknown", keep: int = 30) -> None:
    try:
        CLIPS_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        write_wav(CLIPS_DIR / f"{stamp}-raw.wav", raw_audio)
        if sent_audio is not None:
            write_wav(CLIPS_DIR / f"{stamp}-sent.wav", sent_audio)
        peak = float(np.max(np.abs(raw_audio))) if raw_audio.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(raw_audio)))) if raw_audio.size else 0.0
        info = {
            "words": len(text.split()), "language": language, "mic_rate": mic_rate, "device": device,
            "seconds": round(raw_audio.size / TARGET_SAMPLE_RATE, 2),
            "peak": round(peak, 4), "rms": round(rms, 5),
        }
        (CLIPS_DIR / f"{stamp}.json").write_text(json.dumps(info))
        stamps = sorted({p.name[:15] for p in CLIPS_DIR.iterdir()})
        for old in stamps[:-keep]:
            for f in CLIPS_DIR.glob(old + "*"):
                f.unlink()
    except Exception as exc:  # noqa: BLE001
        log(f"clip not saved: {exc}")


def clear_clips() -> None:
    try:
        found = list(CLIPS_DIR.iterdir())
    except OSError:
        return
    for f in found:  # (each on its own: one that cannot be removed must not save the others)
        try:
            f.unlink()
        except OSError:
            pass


_SCRUBBED = re.compile(rb"^(\d+ words)?\s*$")
_OLD_TEXT = (  # log lines of versions before 3 that held what was dictated: (what comes before it, what may stay)
    (re.compile(rb"^(.*\] \d+\.\d+s \(stt [\d.]+ \+ fix [\d.]+\)(?: \[[^\]]*\])*  )(.*)$"), None),
    (re.compile(rb"^(.*\] (?:heard|cleanup rejected|groq rejected): )(.*)$"), None),
    (re.compile(rb"^(.*\] ignored noise \()(.*?)\)?$"), None),
    (re.compile(rb"^(.*\] parakeet: )(.*)$"),
     re.compile(rb"^(could not load|failed to load|word-time check|word times out of range|\S+ loaded on GPU)")),
)


_LOG_LINE = re.compile(rb"^(?:\d\d-\d\d \d\d:\d\d:\d\d )?\[(?:whisper|murmur)\] ")
_MACHINE = re.compile(rb"^(ggml_|load_backend|whisper_|llama_|objc\[|Traceback |  File \")")


def scrub_log(path: Path, start: int = 0) -> tuple[int, int]:
    """Take what was dictated out of an old log, in place: each such text is overwritten with its
    word count and spaces of the same length, so the file keeps its size and nothing that is
    being appended meanwhile (or an updater that remembers a position in it) is disturbed.
    A dictation of several lines went into the log as several lines: those without the log's
    own beginning, right under a line with text, are more of that text and are blanked too.
    Looks only at what came after `start` (where it got to last time). Returns (lines changed,
    how far it got)."""
    changed = 0
    try:
        with open(path, "r+b") as f:
            if start > f.seek(0, 2):
                start = 0  # the log was started afresh since
            f.seek(start)
            data = f.read()
            data = data[: data.rfind(b"\n") + 1]  # whole lines only: the last one may still be being written
            at, more = start, False  # more: the line above held dictated text
            for line in data.split(b"\n")[:-1]:
                if _LOG_LINE.match(line):
                    more = False
                    for before, fine in _OLD_TEXT:
                        m = before.match(line)
                        if m is None:
                            continue
                        text = m.group(2)
                        if fine is None or not fine.match(text):
                            more = True
                            if not _SCRUBBED.match(text):
                                words = f"{len(text.split())} words".encode()
                                f.seek(at + len(m.group(1)))
                                f.write(words.ljust(len(text)) if len(words) <= len(text) else b" " * len(text))
                                changed += 1
                        break
                elif _MACHINE.match(line):
                    more = False  # a library's own lines, or an error report: not what was said
                elif more and line.strip():
                    f.seek(at)
                    f.write(b" " * len(line))
                    changed += 1
                at += len(line) + 1
            return changed, start + len(data)
    except OSError:
        return changed, start


def scrub_old_text() -> None:
    """Remove what versions before 3 wrote down of the dictations: log lines, and the text kept
    beside each recording. At every start, and only what is new since the last time: an older
    version that ran in between (a step back, then forward again) has written text again."""
    state = load_state()
    done = state.get("scrubbed_to") if isinstance(state.get("scrubbed_to"), dict) else {}
    logs = [Path.home() / "Library" / "Logs" / name for name in ("whisper.log", "murmur.log")]
    logs += [ROOT / name for name in ("whisper.log", "murmur.log")]
    lines, reached = 0, {}
    for p in logs:
        if p.exists():
            n, reached[str(p)] = scrub_log(p, int(done.get(str(p), 0)))
            lines += n
    notes = 0
    try:
        found = list(CLIPS_DIR.glob("*.json"))
    except OSError:
        found = []
    for p in found:  # (each on its own: one damaged note must not keep the text in the others)
        try:
            info = json.loads(p.read_text())
            if "text" in info:
                info["words"] = len(str(info.pop("text")).split())
                p.write_text(json.dumps(info))
                notes += 1
        except (OSError, ValueError, AttributeError, TypeError):
            try:
                p.unlink()  # unreadable: it may hold text all the same
                notes += 1
            except OSError:
                pass
    if reached != done:
        save_state(scrubbed_to=reached)
    if lines or notes:
        log(f"removed dictated text that older versions had written down ({lines} log lines, {notes} notes beside recordings)")


def end_now(code: int) -> None:
    """Leave at once, without the usual winding down: the speech library aborts when the program
    ends while a model is still loaded (seen three times in the log), and launchd would take that
    for a crash and start Whisper again right after Quit."""
    try:
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(code)


def api_key(name: str = "ANTHROPIC_API_KEY") -> str:
    wanted, key = name, os.environ.get(name, "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            k, _, value = line.partition("=")
            if k.strip() == wanted:
                key = value.strip().strip("'\"")
    return key


def load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text())
    except Exception:  # noqa: BLE001
        return {}


def save_state(**changes) -> None:
    state = load_state()
    state.update(changes)
    try:
        tmp = STATE_PATH.with_name(STATE_PATH.name + ".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, STATE_PATH)  # one step: a crash can't leave half a file
    except OSError as exc:
        log(f"could not save settings: {exc}")


def apply_settings(cfg: dict, state: dict | None = None) -> dict:
    """What was chosen in the menu bar (kept in the state file, never in git) wins over config.toml."""
    state = load_state() if state is None else state
    if isinstance(state.get("dictionary"), list):
        cfg["model"]["dictionary"] = [str(w).strip() for w in state["dictionary"] if str(w).strip()]
    if isinstance(state.get("sounds"), bool):
        cfg["ui"]["sounds"] = state["sounds"]
    if isinstance(state.get("fix"), bool):
        cfg["cleanup"]["enabled"] = state["fix"]
    if state.get("trigger") in MODIFIER_TRIGGERS or state.get("trigger") in KEY_TRIGGERS:
        cfg["hotkey"]["trigger"] = state["trigger"]
    return cfg


def front_app() -> str:
    """Name of the app in front ("Mail"); "" when it can't be told."""
    try:
        import AppKit
        with autorelease_pool():  # (asked from threads that have none of their own)
            app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            return str(app.localizedName() or "") if app is not None else ""
    except Exception:  # noqa: BLE001
        return ""


def current_commit() -> str:
    """Short id of the installed version ("08c6a1a"); "" when this folder is not a git checkout."""
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5)
        return done.stdout.strip() if done.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


_core_audio = None


def audio_devices():
    """What macOS has for sound right now, as CoreAudio's own numbers: (its default microphone,
    every device). None when that can't be told. PortAudio only looks when it starts, so a
    change here means it has to be started afresh (Recorder.refresh). Takes 0.04 ms."""
    global _core_audio
    try:
        import ctypes
        import ctypes.util
        if _core_audio is None:
            _core_audio = ctypes.CDLL(ctypes.util.find_library("CoreAudio")
                                      or "/System/Library/Frameworks/CoreAudio.framework/CoreAudio")

        def read(what: bytes) -> tuple:
            # (property, scope "global", element 0) of the system object, which is number 1
            address = (ctypes.c_uint32 * 3)(int.from_bytes(what, "big"), int.from_bytes(b"glob", "big"), 0)
            size = ctypes.c_uint32(0)
            if _core_audio.AudioObjectGetPropertyDataSize(1, address, 0, None, ctypes.byref(size)) != 0:
                raise OSError(what)
            ids = (ctypes.c_uint32 * max(1, size.value // 4))()
            if _core_audio.AudioObjectGetPropertyData(1, address, 0, None, ctypes.byref(size), ids) != 0:
                raise OSError(what)
            return tuple(ids[: size.value // 4])

        return read(b"dIn "), read(b"dev#")
    except Exception:  # noqa: BLE001
        return None


def mic_kind(name: str) -> str:
    low = name.lower()
    if "macbook" in low or "built-in" in low or "ingebouwd" in low:
        return "builtin"
    if "airpods" in low or "bluetooth" in low or "beats" in low or "headset" in low:
        return "bluetooth"
    return "other"


def load_language(default: str) -> str:
    code = load_state().get("language", default)
    if code not in LANGUAGES:
        code = default if default in LANGUAGES else "auto"
        save_language(code)
    return code


def save_language(code: str) -> None:
    save_state(language=code)


def acquire_lock():
    handle = (ROOT / ".whisper.lock").open("w")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("whisper is already running — close the other window first")
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


# --------------------------------------------------------------------------- #
# speech-to-text engines
# --------------------------------------------------------------------------- #

class Whisper:
    """Local whisper.cpp fallback."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.binary = find_whisper_cli()
        model = Path(cfg["model"]["path"])
        self.model = model if model.is_absolute() else ROOT / model
        self.language = str(cfg["model"]["language"])
        self.flags = supported_flags(self.binary) if self.binary else set()
        vad = ROOT / "models" / "ggml-silero-v5.1.2.bin"
        self.vad_args = ["--vad", "-vm", str(vad)] if vad.exists() and "--vad" in self.flags else []
        self.server = None
        self.port = 0

    def available(self) -> bool:
        return bool(self.binary and self.model.exists())

    def start_server(self) -> bool:
        if not self.available():
            return False
        binary = shutil.which("whisper-server") or (
            str(Path(self.binary).with_name("whisper-server"))
            if Path(self.binary).with_name("whisper-server").exists() else None
        )
        if not binary:
            return False
        import atexit
        import socket
        import urllib.request
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        cmd = [binary, "-m", str(self.model), "--host", "127.0.0.1", "--port", str(self.port),
               "-l", str(self.cfg["model"]["language"])] + self.vad_args
        if "--suppress-nst" in self.flags:
            cmd.append("-sns")
        threads = int(self.cfg["model"]["threads"] or 0)
        if threads:
            cmd += ["-t", str(threads)]
        self.server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self.stop_server)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and self.server.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        if self.server.poll() is not None:
            self.server = None
            return False
        return True

    def stop_server(self) -> None:
        if self.server is not None and self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.server.kill()
        self.server = None

    def _via_server(self, wav_path: Path, language: str) -> str:
        import urllib.request
        boundary = uuid.uuid4().hex
        fields = {"response_format": "text", "language": language, "temperature": "0.0"}
        body = b"".join(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
            for k, v in fields.items()
        )
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
                 f"Content-Type: audio/wav\r\n\r\n").encode() + wav_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/inference", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return clean_transcript(resp.read().decode("utf-8", "replace"))

    def transcribe_samples(self, samples: np.ndarray, language: str) -> str:
        if not self.available():
            raise RuntimeError("whisper-cli or model not available")
        with tempfile.TemporaryDirectory(prefix="whisper-") as tmp:
            wav_path = Path(tmp) / "clip.wav"
            write_wav(wav_path, samples)
            if self.server is not None and self.server.poll() is None:
                try:
                    return self._via_server(wav_path, language)
                except Exception as exc:  # noqa: BLE001
                    log(f"whisper-server error, using whisper-cli: {exc}")
            mic_settled(20.0)  # (a program: it waits for a free microphone, but a take must be read in the end)
            cmd = [self.binary, "-m", str(self.model), "-f", str(wav_path), "-l", language, "-nt"] + self.vad_args
            if "--no-prints" in self.flags:
                cmd.append("-np")
            if "--suppress-nst" in self.flags:
                cmd.append("-sns")
            threads = int(self.cfg["model"]["threads"] or 0)
            if threads:
                cmd += ["-t", str(threads)]
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if done.returncode != 0:
                raise RuntimeError(f"whisper failed: {done.stderr.strip()[:300]}")
            return clean_transcript(done.stdout)


class Scribe:
    """ElevenLabs Scribe v2 over 16 kbps Ogg/Opus (~16x smaller than WAV)."""

    HOST = "api.elevenlabs.io"
    CODES = {"en": "eng", "nl": "nld"}

    def __init__(self, key: str, model: str = "scribe_v2", timeout: float = 15.0):
        self.key, self.model, self.timeout = key, model, timeout
        self.conn: http.client.HTTPSConnection | None = None
        self.lock = threading.Lock()
        self.last_used = 0.0

    def _open_locked(self) -> None:
        self._close_locked()
        self.conn = http.client.HTTPSConnection(self.HOST, timeout=self.timeout)
        self.conn.connect()
        self.last_used = time.time()  # wall clock: it keeps counting while the Mac sleeps

    def _close_locked(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:  # noqa: BLE001
                pass
            self.conn = None

    def warm(self) -> None:
        if not self.lock.acquire(blocking=False):
            return  # in use, or another warm-up is still trying: don't queue up behind it
        try:
            if self.conn is None or self.conn.sock is None or (time.time() - self.last_used > 45.0):
                try:
                    self._open_locked()
                except OSError:
                    self._close_locked()
        finally:
            self.lock.release()

    def transcribe_samples(self, samples: np.ndarray, language: str) -> str:
        payload, filename, ctype = encode_opus(samples)
        boundary = uuid.uuid4().hex
        fields = [("model_id", self.model), ("tag_audio_events", "false")]
        code = self.CODES.get(language)
        if code:
            fields.append(("language_code", code))
        body = b"".join(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
            for k, v in fields
        )
        body += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
        headers = {
            "xi-api-key": self.key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "whisper/2",
        }
        for attempt in (1, 2):
            with self.lock:
                try:
                    if self.conn is None or self.conn.sock is None:
                        self._open_locked()
                    assert self.conn is not None
                    self.conn.request("POST", "/v1/speech-to-text", body, headers)
                    resp = self.conn.getresponse()
                    raw = resp.read()
                    self.last_used = time.time()
                    status = resp.status
                except (OSError, http.client.HTTPException):
                    self._close_locked()
                    if attempt == 2:
                        raise
                    continue
            data = json.loads(raw) if raw else {}
            if status != 200:
                raise RuntimeError(f"ElevenLabs {status}")
            return clean_transcript(str(data.get("text", "")))
        return ""


class Engines:
    """Routes speech-to-text across Parakeet (local GPU), Scribe (Opus cloud), and Whisper."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.language = str(cfg["model"]["language"])
        self.primary = str(cfg["model"].get("engine", "parakeet"))
        self.per_language_engine = dict(cfg["model"].get("per_language_engine") or {})
        self.parakeet = None
        self.scribe: Scribe | None = None
        self.whisper = Whisper(cfg)
        self.mic_free = None  # set by the app: is no microphone open or closing?
        self._scribe_off_until = 0.0

    def start(self) -> None:
        want_parakeet = (
            self.primary == "parakeet" or "parakeet" in self.per_language_engine.values()
        )
        if want_parakeet:
            from parakeet import Parakeet
            p = Path(self.cfg["model"].get("parakeet_path", "models/ggml-parakeet-tdt-0.6b-v3-q8_0.bin"))
            p = p if p.is_absolute() else ROOT / p
            if p.exists():
                engine = Parakeet(p, threads=int(self.cfg["model"].get("threads") or 4), use_gpu=True, log=log)
                engine.mic_free = self.mic_free
                if engine.start():
                    self.parakeet = engine
            else:
                log(f"parakeet model not found ({p.name}); falling back")

        el_key = api_key("ELEVENLABS_API_KEY")
        if el_key:
            self.scribe = Scribe(el_key, self.cfg["model"].get("scribe_model", "scribe_v2"))
            if self.primary == "elevenlabs" or "elevenlabs" in self.per_language_engine.values() or self.parakeet is None:
                threading.Thread(target=self.scribe.warm, daemon=True).start()

        # Only keep whisper-server in RAM if neither Parakeet nor Scribe is active.
        if self.parakeet is None and self.scribe is None and self.cfg["model"].get("keep_loaded", True):
            log("loading local Whisper…")
            end = time.monotonic() + 30  # (a program: not while someone is dictating)
            while self.mic_free is not None and not self.mic_free() and time.monotonic() < end:
                time.sleep(0.05)
            self.whisper.start_server()

    def stop(self) -> None:
        if self.parakeet is not None:
            self.parakeet.stop()
            self.parakeet = None
        self.whisper.stop_server()

    def active_engine_name(self, language: str | None = None) -> str:
        lang = language or self.language
        wanted = self.per_language_engine.get(lang, self.primary)
        if wanted == "parakeet" and self.parakeet is not None:
            return "parakeet"
        if wanted == "elevenlabs" and self.scribe is not None:
            return "elevenlabs"
        if self.parakeet is not None:
            return "parakeet"
        if self.scribe is not None:
            return "elevenlabs"
        return "local"

    def warm_for(self, language: str | None = None) -> None:
        if self.scribe is not None and time.monotonic() >= self._scribe_off_until and (
            self.active_engine_name(language) == "elevenlabs" or self.cfg["model"].get("dutch_engine") == "elevenlabs"
        ):
            threading.Thread(target=self.scribe.warm, daemon=True).start()

    def _ask_scribe(self, samples: np.ndarray, lang: str, deadline: float, why: str) -> str:
        """Scribe with a deadline. Returns "" when it fails or is slower than that; it is then left
        alone for 30 s, so a bad connection costs one wait instead of one per take."""
        if self.scribe is None or time.monotonic() < self._scribe_off_until:
            return ""
        out: dict = {}

        def run() -> None:
            try:
                out["text"] = self.scribe.transcribe_samples(samples, lang)
            except Exception as exc:  # noqa: BLE001
                out["error"] = exc

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(deadline)
        if "text" in out:
            return out["text"]
        self._scribe_off_until = time.monotonic() + 30
        problem = f"failed ({out['error']})" if "error" in out else f"slower than {deadline:.1f}s"
        log(f"Scribe ({why}) {problem}; going on without it")
        return ""

    def redo_dutch(self, samples: np.ndarray, deadline: float) -> str:
        """Re-transcribe a Dutch take on Scribe (clearly better Dutch than Parakeet).
        Returns "" when off, failing, or slower than the deadline, so the caller keeps Parakeet's text."""
        if self.cfg["model"].get("dutch_engine") != "elevenlabs":
            return ""
        text = self._ask_scribe(samples, "nl", deadline, "Dutch")
        if text and text[-1].isalnum():
            text += "."
        return text

    def _parakeet_text(self, audio: np.ndarray, level: float = 0.0) -> tuple[str, float]:
        """Parakeet on the take as it is, checked against the audio, and decoded again with noise
        around it when speech got no words. Returns (text, seconds of clear speech still without
        words): the most complete attempt."""
        tries = []
        for lead_s, tail_s in PAD_LADDER:
            padded = pad_with_noise(audio, lead_s, tail_s) if lead_s or tail_s else audio
            raw, spans = self.parakeet.transcribe_timed(padded)
            text = clean_transcript(raw)
            if text and is_hallucination(text):
                text = ""  # a stock phrase is not what was said
            if text and spans is None:
                return text, 0.0  # this library gives no word times, so there is nothing to check
            missed = unheard_speech(audio, spans if text else None, offset=lead_s, level=level)
            tries.append((round(missed, 1) if text else 1e9, -len(text.split()), len(tries), text, missed))
            if (text and missed < MISS_GAP_S) or (not text and missed < MISS_RETRY_S):
                break
        _, _, used, text, missed = min(tries)
        if len(tries) > 1 and text:
            first = "heard nothing" if not tries[0][3] else f"skipped {tries[0][4]:.1f}s of speech"
            now = "complete" if missed < MISS_GAP_S else f"{missed:.1f}s still unheard"
            log(f"parakeet {first} at first; pass {used + 1} of {len(tries)}: {now}")
        return text, missed

    def listen(self, samples: np.ndarray, language: str | None = None, rescue: bool = True) -> tuple[str, bool]:
        """Speech to text. Returns (text, complete); complete is False when clear speech in the take
        ended up without words. rescue=False: don't try the slower engines when Parakeet hears
        nothing in a take with speech (live chunks: the whole take is redone instead).
        A long take is heard in pieces (see LONG_TAKE_S)."""
        long = samples.size > LONG_TAKE_S * TARGET_SAMPLE_RATE
        if long and self.parakeet is not None and self.active_engine_name(language or self.language) == "parakeet":
            level = float(np.percentile(frame_rms(samples), 95))  # how loud speech is in this take
            parts, broken = [], []
            for piece in split_at_pauses(samples):
                try:
                    parts.append(self._listen(piece, language, rescue, level))
                except Exception as exc:  # noqa: BLE001 - this piece is lost, the others are not
                    broken.append(exc)
                    parts.append(("", False))
            if broken and len(broken) == len(parts):
                raise broken[0]
            if broken:
                log(f"{len(broken)} of {len(parts)} pieces of a long take could not be read; the rest is typed")
            return " ".join(text for text, _ in parts if text), all(done for _, done in parts)
        return self._listen(samples, language, rescue)

    def _listen(self, samples: np.ndarray, language: str | None, rescue: bool, level: float = 0.0) -> tuple[str, bool]:
        lang = language or self.language
        order = [self.active_engine_name(lang)]
        order += [cand for cand in ("parakeet", "elevenlabs", "local") if cand not in order]
        complete = True
        failed = []  # engines that broke down (not: heard nothing)
        asked = 0    # engines that listened, whatever they heard
        for name in order:
            text = ""
            if name == "parakeet" and self.parakeet is not None:
                try:
                    text, missed = self._parakeet_text(samples, level)
                except Exception as exc:  # noqa: BLE001
                    log(f"parakeet failed ({exc}); falling back")
                    failed.append(name)
                    continue
                asked += 1
                if text:
                    return text, missed < MISS_GAP_S
                if missed < MISS_EMPTY_S:
                    return "", True  # nothing to hear
                complete = False
                if not rescue:
                    return "", False
                log(f"parakeet heard nothing in a take with {missed:.1f}s of speech, {len(PAD_LADDER)} times; "
                    "trying the other engines")
            elif name == "elevenlabs" and self.scribe is not None:
                if not complete:  # rescue: bounded wait, then on to local Whisper
                    seconds = samples.size / TARGET_SAMPLE_RATE
                    text = self._ask_scribe(samples, lang, 2.5 + 0.1 * seconds, "rescue")
                    if is_hallucination(text):
                        text = ""
                else:
                    try:
                        text = self.scribe.transcribe_samples(samples, lang)
                    except Exception as exc:  # noqa: BLE001
                        log(f"ElevenLabs failed ({exc}); falling back")
                        failed.append(name)
                        continue
                    asked += 1
                if text or complete:
                    return text, True
            elif name == "local" and self.whisper.available():
                try:
                    text = self.whisper.transcribe_samples(samples, lang)
                except Exception as exc:  # noqa: BLE001
                    log(f"local Whisper failed ({exc})")
                    failed.append(name)
                    continue
                asked += 1
                if not complete and is_hallucination(text):
                    text = ""  # a stock phrase from the rescue engine is not a rescue
                if text or complete:
                    return text, True
        if not asked:  # nobody listened at all: that is an error, not silence (the take is kept)
            raise RuntimeError("no speech engine worked (" + ", ".join(failed) + ")" if failed else "there is no speech engine")
        return "", complete

    def transcribe_samples(self, samples: np.ndarray, language: str | None = None) -> str:
        return self.listen(samples, language)[0]


class LiveChunker:
    """Background pause-aware chunker: transcribes completed speech segments while
    the user is still talking, so even a 72-second ramble finishes in ~0.1-0.2s after release.
    transcribe_fn(audio) returns (text, complete). A chunk that comes back incomplete is never
    dropped quietly: the chunker gives up and the caller transcribes the whole take again."""

    def __init__(self, transcribe_fn, in_rate: int,
                 min_s: float = 15.0, pause_s: float = 0.45, max_s: float = 30.0):
        self.transcribe_fn = transcribe_fn
        self.in_rate = int(in_rate) if int(in_rate) > 0 else TARGET_SAMPLE_RATE
        self.min_samples = int(min_s * TARGET_SAMPLE_RATE)
        self.pause_frames = max(5, int(pause_s / 0.02))
        self.max_samples = int(max_s * TARGET_SAMPLE_RATE)
        self.overlap_keep = int(0.15 * TARGET_SAMPLE_RATE)

        self._raw_buf = np.zeros(0, dtype=np.float32)
        self._down = Downsampler(self.in_rate)
        self._pending: list[np.ndarray] = []
        self._pending_n = 0
        self._voiced_frames = 0
        self._silent_frames = 0
        self._rms_history: list[float] = []
        self._noise_floor = 0.006

        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._results: list[str] = []
        self._failed = False
        self._flushed = 0
        self._cancelled = False
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _run(self) -> None:
        try:
            while True:
                seg = self._queue.get()
                if seg is None:
                    break
                if self._cancelled or self._failed:
                    continue
                try:
                    if has_audio(seg):
                        txt, complete = self.transcribe_fn(normalize_audio(seg))
                        if not complete or (txt and is_hallucination(txt)):
                            log("live chunk missed speech; will redo the full take")
                            self._failed = True
                        elif txt:
                            self._results.append(txt)
                except Exception as exc:  # noqa: BLE001
                    log(f"live chunk failed ({exc}); will redo full take")
                    self._failed = True
        finally:
            self._done.set()

    def feed(self, indata: np.ndarray) -> None:
        """Called from the mic callback: fast, non-blocking."""
        if self._cancelled:
            return
        with self._lock:
            self._raw_buf = np.concatenate((self._raw_buf, np.asarray(indata, dtype=np.float32).ravel()))
            step_in = max(1, int(round(self.in_rate * 0.02)))  # 20 ms
            if self._raw_buf.size < step_in:
                return
            n_frames = self._raw_buf.size // step_in
            take = self._raw_buf[: n_frames * step_in]
            self._raw_buf = self._raw_buf[n_frames * step_in :]

            pcm16 = self._down.push(take)
            self._pending.append(pcm16)
            self._pending_n += pcm16.size

            nf = pcm16.size // FRAME
            if nf > 0:
                frames = pcm16[: nf * FRAME].reshape(nf, FRAME)
                rms_vals = np.sqrt(np.mean(np.square(frames), axis=1))
                for val in rms_vals:
                    fval = float(val)
                    self._rms_history.append(fval)
                    if len(self._rms_history) % 25 == 0:
                        self._noise_floor = max(0.004, float(np.percentile(self._rms_history[-250:], 10)))
                    if fval > max(0.008, self._noise_floor * 1.6):
                        self._voiced_frames += 1
                        self._silent_frames = 0
                    else:
                        self._silent_frames += 1

            # Flush on a natural pause after enough speech.
            if (self._pending_n >= self.min_samples
                    and self._voiced_frames >= 50
                    and self._silent_frames >= self.pause_frames):
                self._flush_locked(cut_from_end=self.overlap_keep)
            elif self._pending_n >= self.max_samples:
                # Hard cap: split at the quietest 40ms dip in the last 3s.
                self._flush_at_quietest_locked()

    def _flush_locked(self, cut_from_end: int) -> None:
        buf = np.concatenate(self._pending)
        split = max(FRAME * 10, buf.size - cut_from_end)
        seg = buf[:split]
        rest = buf[split:]
        if self._flushed == 0 and seg.size > int(TRIM_START_S * TARGET_SAMPLE_RATE):
            seg = seg[int(TRIM_START_S * TARGET_SAMPLE_RATE):]
        self._flushed += 1
        self._queue.put(seg)
        self._pending = [rest] if rest.size else []
        self._pending_n = rest.size
        self._voiced_frames = 0
        self._silent_frames = 0

    def _flush_at_quietest_locked(self) -> None:
        buf = np.concatenate(self._pending)
        search_len = min(buf.size // 2, 3 * TARGET_SAMPLE_RATE)
        tail = buf[-search_len:]
        win = FRAME * 2  # 40 ms
        n = tail.size // win
        if n > 0:
            energies = np.mean(np.square(tail[: n * win].reshape(n, win)), axis=1)
            best_idx = int(np.argmin(energies))
            cut_from_end = search_len - (best_idx * win + win // 2)
        else:
            cut_from_end = self.overlap_keep
        self._flush_locked(cut_from_end=cut_from_end)

    def cancel(self) -> None:
        self._cancelled = True
        self._queue.put(None)

    def finish(self, timeout: float = 12.0) -> tuple[str | None, int]:
        """Finish chunking. Returns (stitched_text, chunk_count), or (None, 0) if no
        mid-take chunk was flushed or if any chunk failed (caller runs full single pass)."""
        with self._lock:
            if self._flushed == 0 or self._failed:
                self._cancelled = True
                self._queue.put(None)
                return None, 0
            self._pending.append(self._down.push(self._raw_buf, last=True))
            self._raw_buf = np.zeros(0, dtype=np.float32)
            tail = np.concatenate(self._pending) if self._pending else np.zeros(0, dtype=np.float32)
            self._pending = []
            self._pending_n = 0
            trim_end = int(TRIM_END_S * TARGET_SAMPLE_RATE)
            if tail.size > trim_end + FRAME * 10:
                tail = tail[:-trim_end]
                if has_audio(tail):
                    self._flushed += 1
                    self._queue.put(tail)
            count = self._flushed
            self._queue.put(None)

        if not self._done.wait(timeout) or self._failed:
            self._cancelled = True  # don't keep decoding chunks next to the full pass that follows
            return None, 0
        return " ".join(self._results).strip(), count


# --------------------------------------------------------------------------- #
# clipboard + typing
# --------------------------------------------------------------------------- #

def paste_text(text: str, cfg: dict) -> None:
    text = text.strip()
    if not text:
        return
    if cfg["output"]["trailing_space"]:
        text += " "

    if cfg["output"].get("method", "type") == "type":
        delay_s = max(0.001, float(cfg["output"].get("type_delay_ms", 3.0)) / 1000.0)
        type_text(text, delay_s=delay_s)
        return

    import AppKit
    board = AppKit.NSPasteboard.generalPasteboard()
    saved = save_clipboard(board) if cfg["output"]["restore_clipboard"] else None
    board.clearContents()
    board.setString_forType_(text, AppKit.NSPasteboardTypeString)
    time.sleep(0.03)
    send_cmd_v()
    if saved is not None:
        time.sleep(0.4)
        restore_clipboard(board, saved)


def save_clipboard(board) -> list[list[tuple[str, object]]]:
    items = []
    for item in board.pasteboardItems() or []:
        entry = []
        for kind in item.types():
            data = item.dataForType_(kind)
            if data is not None:
                entry.append((kind, data))
        items.append(entry)
    return items


def restore_clipboard(board, items) -> None:
    import AppKit
    board.clearContents()
    if not items:
        return
    restored = []
    for entry in items:
        item = AppKit.NSPasteboardItem.alloc().init()
        for kind, data in entry:
            item.setData_forType_(data, kind)
        restored.append(item)
    board.writeObjects_(restored)


TYPE_CHUNK = 20


def type_text(text: str, delay_s: float = 0.003) -> None:
    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    chunks, buf = [], ""
    for ch in text:
        if len((buf + ch).encode("utf-16-le")) // 2 > TYPE_CHUNK:
            chunks.append(buf)
            buf = ""
        buf += ch
    if buf:
        chunks.append(buf)
    for chunk in chunks:
        length = len(chunk.encode("utf-16-le")) // 2
        for is_down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(source, 0, is_down)
            Quartz.CGEventSetFlags(event, 0)
            Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, OWN_EVENT)
            Quartz.CGEventKeyboardSetUnicodeString(event, length, chunk)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(delay_s)


def send_cmd_v() -> None:
    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    for is_down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(source, 9, is_down)
        Quartz.CGEventSetFlags(event, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, OWN_EVENT)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.01)


# --------------------------------------------------------------------------- #
# recorder
# --------------------------------------------------------------------------- #

class Recorder:
    def __init__(self):
        self.stream = None
        self.rate = TARGET_SAMPLE_RATE
        self.chunks: list[np.ndarray] = []
        self.level = 0.0
        self.wedged = False
        self.active = False
        self.closing = None
        self.closing_since = 0.0
        self.heard_at = 0.0   # when the audio thread last called
        self.cycle = 0        # and with how many frames
        self.on_chunk = None  # gets every block of the take, at 16 kHz
        self.down = None      # brings the microphone's rate down to 16 kHz as the sound arrives
        self.audio_lock = threading.Lock()  # the audio thread and the end of a take share chunks and down
        self.glitches = 0     # times the audio system said it had to drop sound in this take
        self.speech = 0.0     # how loud this take's voice is (block loudness, slowly forgetting)
        self.voice_at = 0.0   # when a block last sounded like voice
        self.live = threading.Event()  # set once the open microphone has delivered its first sound
        self.stale = False             # the last stream delivered nothing: start PortAudio afresh
        self.device = "unknown"        # name of the microphone in use
        self.wanted = ""               # the microphone picked in the menu; "" = the one macOS uses
        self.lock = threading.Lock()   # PortAudio is started afresh, and read for the menu, by one thread at a time
        self.opening = False           # a microphone is being opened right now (see free)
        self._seen = None              # macOS's sound devices when PortAudio last looked (audio_devices)
        self._listed: tuple[list[str], str] = ([], "")  # the microphones as last shown in the menu

    def _callback(self, indata, frames, time_info, status) -> None:
        now = time.monotonic()
        self.heard_at, self.cycle = now, frames
        if not self.active:
            return
        if status:  # the audio system could not hand over everything (the program kept it waiting)
            self.glitches += 1
        with self.audio_lock:
            if not self.active:
                return
            if self.down is None or self.down.src != self.rate:
                self.down = Downsampler(self.rate)
            pcm = self.down.push(indata)
            self.chunks.append(pcm)
        self.live.set()
        if self.on_chunk is not None:
            try:
                self.on_chunk(pcm)
            except Exception:  # noqa: BLE001
                pass
        rms = float(np.sqrt(np.mean(np.square(indata))))
        self.level = min(1.0, (rms * 14) ** 0.6)
        self.speech = max(rms, self.speech * 0.9995)
        if rms > max(0.006, 0.2 * self.speech):
            self.voice_at = now

    def voiced(self, within: float) -> bool:
        """Did the microphone hear a voice in the last `within` seconds?"""
        return time.monotonic() - self.voice_at < within

    def ready(self, gone=lambda: False) -> bool:
        """Before a new take: wait until the last microphone stream is closed. macOS can stall a
        close for 5 s (see stop); only one that outlasts that means the microphone is stuck
        (`wedged`). Also False, without that, as soon as `gone()` says the key press is over."""
        while self.closing is not None and not self.closing.wait(0.05):
            if time.monotonic() - self.closing_since > MIC_REOPEN_WAIT_S:
                self.wedged = True
                log("microphone still not closed; restarting")
                return False
            if gone():
                return False
        return True

    def refresh(self) -> None:
        """PortAudio lists the sound devices once, when it starts: a microphone connected later
        is not in its list, and "the one macOS uses" stays what it was then. So when macOS's own
        list has changed since, PortAudio is started afresh (1 ms). Only between takes, with
        self.lock held."""
        now = audio_devices()
        if now is None or now == self._seen:
            return
        if self.stream is not None or self.closing_now():
            return  # a microphone is open or still closing: next time
        sd._terminate()
        sd._initialize()
        if self._seen is not None and now[0] != self._seen[0]:  # (devices come and go all day; this is the one that matters)
            log(f"macOS switched microphones; now: {self.device_name()}")
        self._seen = now

    def start(self) -> None:
        self.opening = True
        try:
            self._start()
        finally:
            self.opening = False

    def _start(self) -> None:
        with self.lock:
            if self.stale:
                self.stale = False
                sd._terminate()
                sd._initialize()
                self._seen = audio_devices() or self._seen
                log(f"microphone reset, now using: {self.device_name()}")
            else:
                self.refresh()
            try:
                self._open()
            except RuntimeError:
                sd._terminate()
                sd._initialize()
                self._open()
                log(f"microphone changed, now using: {self.device_name()}")
            self.device = self.device_name()

    def _device(self):
        """PortAudio's number for the microphone picked in the menu. None: the one macOS uses
        (also while the picked one is not connected)."""
        if self.wanted:
            try:
                for index, device in enumerate(sd.query_devices()):
                    if device["max_input_channels"] > 0 and device["name"] == self.wanted:
                        return index
            except Exception:  # noqa: BLE001
                pass
        return None

    def device_name(self) -> str:
        try:
            index = self._device()
            found = sd.query_devices(index) if index is not None else sd.query_devices(kind="input")
            return str(found["name"])
        except Exception:  # noqa: BLE001
            return "unknown"

    def microphones(self) -> tuple[list[str], str]:
        """For the menu: the names of all microphones, and of the one macOS uses. While a
        microphone is being opened (a slow one, or one that hangs) the last known list is given:
        the menu must never wait for that."""
        if not self.lock.acquire(timeout=0.2):
            return self._listed
        try:
            self.refresh()
            names = [str(d["name"]) for d in sd.query_devices() if d["max_input_channels"] > 0]
            self._listed = names, str(sd.query_devices(kind="input")["name"])
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.lock.release()
        return self._listed

    def free(self) -> bool:
        """No microphone open, none being opened, and none still closing: a program may be started."""
        return self.stream is None and not self.opening and not self.closing_now()

    def closing_now(self) -> bool:
        return self.closing is not None and not self.closing.is_set()

    def _open(self) -> None:
        self.chunks = []
        self.level = 0.0
        self.down = None
        self.glitches = 0
        self.speech = self.voice_at = 0.0
        self.live.clear()
        self.active = True
        errors = []
        device = self._device()
        for rate in (48000, 44100, TARGET_SAMPLE_RATE, 32000):
            try:
                with self.audio_lock:  # the first blocks arrive before start() returns: the rate is known by then
                    self.rate, self.down, self.chunks = rate, None, []
                stream = sd.InputStream(
                    device=device, channels=1, samplerate=rate, dtype="float32", callback=self._callback,
                )
                stream.start()
                self.stream = stream
                return
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{rate}Hz: {exc}")
        raise RuntimeError("could not open microphone\n  " + "\n  ".join(errors))

    def stop(self, wait: bool = True) -> np.ndarray:
        self.active = False
        stream = self.stream
        halted, done = threading.Event(), threading.Event()
        began = time.monotonic()
        if stream is not None:  # "closing" before the stream is let go: PortAudio is never restarted under it (refresh)
            self.closing, self.closing_since = done, began
        self.stream = None
        with self.audio_lock:  # (the audio thread may be in the middle of a block)
            chunks, self.chunks = self.chunks, []
            if self.down is not None and chunks:
                chunks.append(self.down.push(np.zeros(0, dtype=np.float32), last=True))  # what the filter still holds
            self.down = None
        self.level = 0.0
        if stream is not None:

            def close() -> None:
                try:
                    stream.stop()
                except Exception:  # noqa: BLE001
                    pass
                halted.set()
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
                done.set()
                if time.monotonic() - began > 1.0:  # 0.15-0.3 s is normal
                    log(f"microphone took {time.monotonic() - began:.1f}s to close")

            threading.Thread(target=close, daemon=True).start()
            # Nothing else until the microphone's audio thread has gone quiet: no call for over two
            # of its cycles, some 25 ms (the stop call itself only returns after 150-300 ms). If
            # that thread has to wait for this program while it stops, macOS stalls the stop for
            # 5 s and the next take cannot start: it did when the pop sound was started in that
            # very moment (see play).
            cycle = self.cycle / self.rate if self.cycle and self.rate else 0.011
            quiet = min(max(2.2 * cycle, 0.02), max(0.06, 1.2 * cycle))  # long cycles (Bluetooth): at least one
            while (not halted.is_set() and time.monotonic() - began < MIC_HALT_WAIT_S
                   and time.monotonic() - self.heard_at < quiet):
                time.sleep(0.002)
            if wait and not done.wait(max(0.0, began + MIC_CLOSE_TIMEOUT_S - time.monotonic())):
                log("microphone slow to close; checking again before the next take")
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([c.reshape(-1) for c in chunks])


# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #

IDLE, RECORDING, BUSY = "idle", "recording", "busy"


class WhisperApp:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.engines = Engines(cfg)
        self.recorder = Recorder()
        self.engines.mic_free = self.recorder.free
        global _mic_closing
        _mic_closing = lambda: not self.recorder.free()  # noqa: E731
        self.commands: queue.Queue[tuple[str, float]] = queue.Queue()
        self._wake = threading.Event()  # ends the watchdog's long wait while nothing is going on
        self.state = IDLE
        self._starting = False
        self._release_at = 0.0  # when the trigger key was last let go
        self._other_at = 0.0    # when another key was last pressed (Option plus a key is a shortcut)
        self.pressed_at = 0.0
        self.tap = None
        self._tap_loop = None           # the keyboard listener's own run loop
        self._heard_key = False
        self._mic_lost = False          # the microphone went away in the middle of the take
        self._starting_since = 0.0
        self._leftovers: list = []      # takes an earlier run did not finish (found before this run's first)
        self._local_fixer = None        # the grammar fixer this Mac runs itself, from the moment it starts loading
        self._fixer_lock = threading.Lock()
        self._stopping = False
        self._lock = None
        self.hud = None
        self.menu = None
        self.app = None
        self.cleaner = None
        self.trigger = str(cfg["hotkey"]["trigger"]).lower()
        self.commit = ""
        self._loading = False           # run() sets it until the speech model and grammar fixer are loaded
        self._cleaned = False
        self._cleanup_lock = threading.Lock()
        self._ping_at = None            # when the main thread was last asked to answer; None: it has
        self._pong_at = time.monotonic()
        self.chunker: LiveChunker | None = None
        self.state_since = time.monotonic()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.jobs: queue.Queue = queue.Queue()
        self.job_since = None
        self.typed_at = 0.0
        self._fix_off_until = 0.0
        self._fix_misses = 0                 # deadline misses in a row (cloud fixer)
        self._fix_slow = 0                   # words of the take the local fixer just ran out of time on
        self._fix_too_long = (10 ** 9, 0.0)  # (words, when): it did so twice in a row, up to that many words
        self._dead_takes = 0               # takes in a row without any sound from the microphone
        self._warned: dict[str, float] = {}
        self._show_lock = threading.Lock()
        self.history = store.History()
        self.stats = store.Stats()
        self._levels = None  # how loud real dictations are, per kind of microphone (read when first needed)
        self._in_flight: set = set()        # safety copies of the takes being worked on right now
        self._icon_state = ""               # the menu-bar icon as last seen: shown, hidden or unseen
        self._ending = threading.Lock()     # held from a take's microphone stop to its safety copy
        self.pending = store.Pending()
        self.processor = threading.Thread(target=self._processor, daemon=True)
        self.watchdog = threading.Thread(target=self._watchdog, daemon=True)

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, value: str) -> None:
        changed = value != getattr(self, "_state", None)
        if changed:
            self.state_since = time.monotonic()
        self._state = value
        if changed:
            self._wake.set()

    def run(self) -> None:
        self._lock = acquire_lock()
        if self.trigger not in TRIGGER_TITLES:
            raise SystemExit(f"unknown trigger {self.trigger!r}")
        self._watch_signals()
        self._loading = True
        self._leftovers = self.pending.leftovers()  # before the first key press: only an earlier run's
        self.commit = current_commit()              # (a program: also before the first key press)
        self.thread.start()
        helper()  # the helper that starts our sounds and notifications: ready now, not in the middle of the first take

        state = load_state()
        self.engines.language = load_language(self.engines.language)
        self.recorder.wanted = str(state.get("mic") or "")
        self.history.enabled = state.get("history") is not False

        if not self._start_tap():
            log("no keyboard access — grant Accessibility + Input Monitoring")
            if not os.environ.get("WHISPER_INSTALLING"):  # install.sh retries quietly while she flips the switches
                notify("Whisper needs permission", "Grant Accessibility and Input Monitoring, then restart.")
                open_settings("accessibility")
            raise SystemExit(1)
        try:
            _ax = can_type()
            _im = bool(Quartz.CGPreflightListenEventAccess())
            _en = bool(Quartz.CGEventTapIsEnabled(self.tap)) if self.tap is not None else False
            log(f"permissions: accessibility={'yes' if _ax else 'no'} input_monitoring={'yes' if _im else 'no'} tap_enabled={'yes' if _en else 'no'}")
            if not _im:
                Quartz.CGRequestListenEventAccess()
        except Exception as exc:  # noqa: BLE001
            log(f"permission check error: {exc}")

        import hud as ui
        self.ui = ui
        self.app = ui.ensure_app()
        if self.cfg["ui"].get("hud", True):
            try:
                self.hud = ui.Island(lambda: self.recorder.level, on_click=self._island_clicked,
                                     on_place=lambda where: log(f"island: {where}"))
                self.hud.tag = self.engines.language.upper()
            except Exception as exc:  # noqa: BLE001
                log(f"hud disabled: {exc}")
        try:
            self.menu = ui.MenuBar(self)
        except Exception as exc:  # noqa: BLE001
            log(f"menu bar disabled: {exc}")
        self.watchdog.start()
        threading.Thread(target=self._load, daemon=True).start()
        try:
            ui.run(self.app, on_terminate=self._terminate)
        finally:
            log("bye")
            self._cleanup()

    def _load(self) -> None:
        """The slow part of starting happens beside the main thread: the menu bar and the island
        are there from the first moment. Takes are typed as soon as the speech model is loaded;
        the grammar fixer (up to a minute and a half on a Mac that runs it itself) joins when it
        is ready, and until then text is typed as heard."""
        try:
            log(f"Whisper {VERSION}" + (f" ({self.commit})" if self.commit else ""))
            self.engines.start()
            log(f"speech to text: {self.engines.active_engine_name()} (language={self.engines.language})")
            self._loading = False
            self.processor.start()
            for path in self._leftovers:  # a job each: the time limit on a job is meant for one take
                self.jobs.put(("recover", [path]))
            log(f"language: {LANGUAGES.get(self.engines.language, self.engines.language)} (switch in the menu bar)")
            ensure_microphone_access()
            threading.Thread(target=scrub_old_text, daemon=True).start()
            # Said as soon as dictating works: the updater takes this line as "the new version starts".
            log(f"ready — hold {self.trigger.replace('_', ' ').title()} and talk")
            self._icon_check()
        except BaseException as exc:  # noqa: BLE001 - a start that fails must end the program, not leave half of one
            if self._stopping:
                return  # Whisper was quit while it was starting: that is no failed start
            log(f"could not start: {exc!r}")
            self._force_exit(0, 1)
            return
        try:
            self._load_fixer()
        except Exception as exc:  # noqa: BLE001 - without it text is typed as heard: no reason to stop
            if not self._stopping:
                log(f"the grammar fixer could not be loaded ({type(exc).__name__}); text is typed as heard")

    def _load_fixer(self) -> None:
        """Load the grammar fixer if it is wanted and not there yet. One at a time: the menu's
        switch can ask again while it is still loading."""
        with self._fixer_lock:
            if self.cleaner is None and self.cfg["cleanup"].get("enabled", True) and not self._stopping:
                self.cleaner = self._init_cleaner()

    def _watch_signals(self) -> None:
        """Ctrl-C and `kill` end Whisper cleanly. The main thread sits in macOS's own loop, where
        Python never gets round to a signal handler, so the signal comes through a pipe to a
        thread that does."""
        read_end, write_end = os.pipe()
        os.set_blocking(write_end, False)
        signal.set_wakeup_fd(write_end, warn_on_full_buffer=False)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: None)  # (the pipe does the work)

        def wait() -> None:
            os.read(read_end, 1)
            self._stop()

        threading.Thread(target=wait, daemon=True).start()

    def _init_cleaner(self):
        if not self.cfg["cleanup"].get("enabled", True):
            return None
        names = self.cfg["model"].get("dictionary") or []
        engine = self.cfg["cleanup"].get("engine", "groq")
        local_cleaner = None

        from cleanup import ClaudeCleaner, Cleaner, GroqCleaner

        # Only load local LLM if no cloud fixer key is present.
        has_cloud = bool(api_key("GROQ_API_KEY") or api_key("ANTHROPIC_API_KEY"))
        if not has_cloud:
            model = Path(self.cfg["cleanup"]["model"])
            model = model if model.is_absolute() else ROOT / model
            if model.exists():
                log("loading local grammar fixer…")
                local_cleaner = Cleaner(model, log, names)
                local_cleaner.idle = self.recorder.free  # it starts its server only between takes
                self._local_fixer = local_cleaner        # known from here on, so it is stopped whenever Whisper ends
                if not local_cleaner.start():
                    local_cleaner = None

        claude = None
        if api_key("ANTHROPIC_API_KEY"):
            claude = ClaudeCleaner(
                api_key("ANTHROPIC_API_KEY"),
                self.cfg["cleanup"].get("claude_model", "claude-haiku-5-5"),
                local_cleaner, log, names,
            )

        if engine == "groq" and api_key("GROQ_API_KEY"):
            model = self.cfg["cleanup"].get("groq_model", "qwen/qwen3.8-27b")
            fixer = GroqCleaner(api_key("GROQ_API_KEY"), model, claude or local_cleaner, log, names)
            threading.Thread(target=fixer.warm, daemon=True).start()
            log(f"grammar fixer: {model} via Groq")
            return fixer
        if claude is not None:
            threading.Thread(target=claude.warm, daemon=True).start()
            log(f"grammar fixer: {self.cfg['cleanup'].get('claude_model', 'claude-haiku-5-5')} via Claude")
            return claude
        return local_cleaner

    def _stop(self, signum=None, frame=None) -> None:
        if self._stopping:
            return
        self._stopping = True
        self._wake.set()
        threading.Thread(target=self._force_exit, args=(5.0, 0), daemon=True).start()
        if self.app is not None:
            self.ui.stop(self.app)  # run() goes on behind ui.run and cleans up

    def quit(self) -> None:
        self._stop()

    def _stop_helpers(self) -> None:
        """End the programs Whisper started (the local Whisper server, the grammar fixer): they
        hold gigabytes of memory and must never outlive it."""
        for owner, name in ((getattr(self.engines, "whisper", None), "stop_server"), (self.cleaner, "stop"),
                            (self._local_fixer, "stop")):
            try:
                if hasattr(owner, name):
                    getattr(owner, name)()
            except Exception:  # noqa: BLE001
                pass

    def _cleanup(self) -> None:
        """The tidy end, once, whichever way Whisper stops: Quit in the menu, a signal, or macOS
        ending the app (logging out), which never comes back to Python."""
        with self._cleanup_lock:
            if self._cleaned:
                return
            self._cleaned = True
        self._stopping = True
        self._wake.set()
        self._save_open_take()  # first: nothing else here is worth as much
        try:
            self._remove_tap()
        except Exception:  # noqa: BLE001
            pass
        self._stop_helpers()
        try:
            if self.recorder.stream is not None:
                self.recorder.stop()
            if self.jobs.unfinished_tasks == 0:  # (never pull the speech model from under a take being read)
                self.engines.stop()
        except Exception:  # noqa: BLE001
            pass

    def _save_open_take(self) -> None:
        """Whisper is stopping in the middle of a take (Quit, an update, a restart): what was
        said so far is kept, and the next start finishes it (it is then in the menu)."""
        held = self._ending.acquire(timeout=1.0)  # a take that is just ending gets its safety copy first
        try:
            if self.state == RECORDING and self.recorder.stream is not None:
                audio = self.recorder.stop(wait=False)
                if audio.size >= 0.3 * TARGET_SAMPLE_RATE and self.pending.save(audio, self.engines.language):
                    log("stopping in the middle of a take; what was said is kept for the next start")
        except Exception as exc:  # noqa: BLE001
            log(f"stopping in the middle of a take, and it could not be kept ({type(exc).__name__}: {exc})")
        finally:
            if held:
                self._ending.release()

    def _terminate(self) -> None:
        """macOS is ending the app (logging out, or a Quit from outside)."""
        self._cleanup()
        end_now(0)

    def _force_exit(self, delay: float, code: int) -> None:
        time.sleep(delay)
        log("forcing exit")
        self._stop_helpers()
        os._exit(code)

    def _restart(self, why: str) -> None:
        log(f"restarting: {why}")
        self._save_open_take()  # first of all: nothing below may stand between a take and its safety copy
        try:
            if self.hud is not None:
                self.hud.set(None)
            notify("Whisper restarting", why, self.cfg)
        except Exception:  # noqa: BLE001
            pass
        self._force_exit(0, 3)

    # -- watchdog ----------------------------------------------------------- #

    def _trigger_held(self) -> bool:
        state = Quartz.kCGEventSourceStateHIDSystemState
        if self.trigger in KEY_TRIGGERS:
            return bool(Quartz.CGEventSourceKeyState(state, KEY_TRIGGERS[self.trigger]))
        keycode, flag_name = MODIFIER_TRIGGERS[self.trigger]
        return bool(Quartz.CGEventSourceKeyState(state, keycode)) or bool(
            Quartz.CGEventSourceFlagsState(state) & getattr(Quartz, flag_name)
        )

    def _watchdog(self) -> None:
        up_polls = 0
        asked_end_at = None
        tap_warned = False
        while not self._stopping:
            if (self.state == IDLE and not self._starting and self.jobs.unfinished_tasks == 0
                    and self.commands.empty()):
                self._wake.wait(WATCHDOG_IDLE_S)  # nothing going on: sleep until a key is pressed
            else:
                time.sleep(WATCHDOG_POLL_S)
            self._wake.clear()
            if self._stopping:
                return
            try:
                if self.tap is not None:
                    if not Quartz.CGEventTapIsEnabled(self.tap):
                        Quartz.CGEventTapEnable(self.tap, True)
                        if not tap_warned:
                            log("watchdog: keyboard listener was off; re-enabled")
                            tap_warned = True
                    else:
                        tap_warned = False
                now = time.monotonic()
                age = now - self.state_since
                if self.state != RECORDING:
                    up_polls, asked_end_at = 0, None
                elif asked_end_at is None:
                    # Our own typing upsets the key state the system reports, so while the take
                    # before this one is still worked on or typed, or was typed since the key went
                    # down, an "up" reading means nothing.
                    typed_during_take = self.jobs.unfinished_tasks > 0 or self.typed_at >= self.pressed_at
                    up_polls = 0 if typed_during_take or self._trigger_held() else up_polls + 1
                    if up_polls >= 2:
                        log("watchdog: key is up but still listening; finishing the take")
                        self.commands.put(("trigger_up", now))
                        asked_end_at = now
                    elif age > MAX_RECORD_S:
                        log("watchdog: take too long; finishing it")
                        self.commands.put(("trigger_up", now))
                        asked_end_at = now
                    elif 0 < getattr(self.recorder, "heard_at", 0) < now - MIC_LOST_S:
                        # unplugged, out of battery, out of range: finish with what was heard
                        log(f"the microphone ({self.recorder.device}) stopped in the middle of a take; finishing it")
                        self._mic_lost = True
                        self.recorder.stale = True
                        self.commands.put(("trigger_up", now))
                        asked_end_at = now
                elif now - asked_end_at > 10:
                    self._restart("Whisper got stuck while listening, so it is restarting.")
                busy_for = now - self.job_since if self.job_since else 0
                if busy_for > MAX_BUSY_S:
                    self._restart(f"Whisper was stuck working for {busy_for:.0f} s, so it is restarting.")
                if self._starting and now - self._starting_since > MIC_OPEN_MAX_S:
                    self._restart("The microphone did not open, so Whisper is restarting.")
                self._check_main(now)
            except Exception as exc:  # noqa: BLE001
                log(f"watchdog error: {exc}")

    def _check_main(self, now: float) -> None:
        """The main thread draws the island and runs the menu. Ask it to answer every few seconds;
        when it has not for half a minute and nothing is being dictated, start afresh."""
        if self.app is None:
            return
        if self._ping_at is None:
            if now - self._pong_at >= WATCHDOG_IDLE_S - 0.5:
                self._ping_at = now
                self.ui.on_main(self._pong)
        elif (now - self._ping_at > MAIN_STUCK_S and self.state == IDLE and not self._starting
              and self.jobs.unfinished_tasks == 0):
            self._restart("Whisper's menu stopped answering, so it is restarting.")

    def _pong(self) -> None:
        self._ping_at, self._pong_at = None, time.monotonic()

    # -- what the menu bar shows and changes (hud.MenuBar calls these, on the main thread) -- #

    languages = LANGUAGES

    @property
    def language(self) -> str:
        return self.engines.language

    def recent(self) -> list[dict]:
        return self.history.items()

    def clear_history(self) -> None:
        """Forget what was dictated: the texts and the recordings kept beside them."""
        self.history.clear()
        clear_clips()
        self.pending.clear(keep=set(self._in_flight))

    def microphones(self) -> tuple[list[str], str, str]:
        """(all microphones, the one picked or "" for the one macOS uses, the one macOS uses)."""
        names, default = self.recorder.microphones()
        return names, self.recorder.wanted if self.recorder.wanted in names else "", default

    def set_microphone(self, name: str) -> None:
        self.recorder.wanted = name
        self._dead_takes = 0
        save_state(mic=name)
        log(f"microphone picked in the menu: {name or 'the one macOS uses'}")

    def dictionary(self) -> list[str]:
        return list(self.cfg["model"].get("dictionary") or [])

    def set_dictionary(self, words: list[str]) -> None:
        self.cfg["model"]["dictionary"] = list(words)
        save_state(dictionary=list(words))
        fixer = self.cleaner
        while fixer is not None:  # the grammar fixer, and the ones it falls back on
            fixer.names = list(words)
            fixer = getattr(fixer, "fallback", None)
        log(f"dictionary: {len(words)} words")

    def switches(self) -> dict:
        return {
            "sounds": ("Sounds", bool(self.cfg["ui"]["sounds"])),
            "fix": ("Tidy up grammar and filler words", bool(self.cfg["cleanup"].get("enabled", True))),
            "history": ("Keep recent dictations", self.history.enabled),
        }

    def set_switch(self, key: str, on: bool) -> None:
        if key == "sounds":
            self.cfg["ui"]["sounds"] = on
        elif key == "fix":
            self.cfg["cleanup"]["enabled"] = on
            if on:  # (it may have been off when Whisper started)
                threading.Thread(target=self._load_fixer, daemon=True).start()
        elif key == "history":
            self.history.enabled = on
            if not on:
                self.clear_history()
        else:
            return
        save_state(**{key: on})
        log(f"{key}: {'on' if on else 'off'} (menu bar)")

    def triggers(self) -> tuple[dict, str]:
        shown = {key: title for key, title in TRIGGER_TITLES.items() if key in MODIFIER_TRIGGERS or key == self.trigger}
        return shown, self.trigger

    def set_trigger(self, key: str) -> None:
        if key in TRIGGER_TITLES and self.state == IDLE and not self._starting:
            self.trigger = key
            self.cfg["hotkey"]["trigger"] = key
            save_state(trigger=key)
            log(f"key to hold: {TRIGGER_TITLES[key]}")

    def hint(self) -> str:
        return f"Hold {TRIGGER_TITLES.get(self.trigger, self.trigger)} to dictate"

    def health(self) -> tuple[bool, str]:
        """Is everything working, and one line about it."""
        if self._loading:
            return False, "Starting up…"
        if not can_type():
            return False, "Can't type yet — allow it in Accessibility"
        if self.tap is None or not Quartz.CGEventTapIsEnabled(self.tap):
            return False, "Keyboard listener is off — reopen Whisper"
        if self._dead_takes >= 2:
            return False, f"No sound from {self.recorder.device}"
        if self.engines.parakeet is None and self.engines.scribe is None and not self.engines.whisper.available():
            return False, "No speech engine — run the installer again"
        return True, f"Version {VERSION}" + (f" · {self.commit}" if self.commit else "") + " · all checks passed"

    def _island_clicked(self) -> None:
        if self.menu is not None:
            self.menu.open()

    def set_language(self, code: str) -> None:
        if code not in LANGUAGES:
            return
        self.engines.language = code
        save_language(code)
        if self.hud is not None:
            self.hud.tag = code.upper()
        if getattr(self, "menu", None) is not None:
            self.menu.show(code)
        log(f"language: {LANGUAGES[code]} (stt={self.engines.active_engine_name(code)})")

    def _start_tap(self) -> bool:
        """The keyboard listener gets a thread and a run loop of its own, so a busy main thread
        (drawing, a menu held open, loading) never delays a key press."""
        started = threading.Event()

        def listen() -> None:
            ok = self._install_tap()
            if ok:
                self._tap_loop = CFRunLoopGetCurrent()
            started.set()
            if ok:
                CFRunLoopRun()

        threading.Thread(target=listen, daemon=True).start()
        started.wait(10)
        return self.tap is not None

    def _install_tap(self) -> bool:
        mask = (
            Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
            | Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
            | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
        )

        def callback(proxy, event_type, event, refcon):
            if event_type in (Quartz.kCGEventTapDisabledByTimeout,
                              Quartz.kCGEventTapDisabledByUserInput):
                if self.tap is not None:
                    Quartz.CGEventTapEnable(self.tap, True)
                log("keyboard listener was paused by macOS; re-enabled")
                return event
            try:
                with autorelease_pool():  # (this thread's loop has none of its own)
                    self._handle(event_type, event)
            except Exception as exc:  # noqa: BLE001
                log(f"event error: {exc}")
            return event

        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            mask,
            callback,
            None,
        )
        if tap is None:
            return False
        self.tap = tap
        source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(tap, True)
        return True

    def _remove_tap(self) -> None:
        if self.tap is not None:
            Quartz.CGEventTapEnable(self.tap, False)
            Quartz.CFMachPortInvalidate(self.tap)
            self.tap = None
        if self._tap_loop is not None:
            CFRunLoopStop(self._tap_loop)
            self._tap_loop = None

    def _handle(self, event_type, event) -> None:
        now = time.monotonic()
        if Quartz.CGEventGetIntegerValueField(event, Quartz.kCGEventSourceUserData) == OWN_EVENT:
            return
        if not self._heard_key:  # (says in the log that the listener really gets the keys; never which)
            self._heard_key = True
            log("keyboard listener: hearing keys")

        if event_type == Quartz.kCGEventFlagsChanged:
            if self.trigger not in MODIFIER_TRIGGERS:
                return
            keycode, flag_name = MODIFIER_TRIGGERS[self.trigger]
            if Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode) != keycode:
                return
            flags = Quartz.CGEventGetFlags(event)
            is_down = bool(flags & getattr(Quartz, flag_name))
            if not is_down:
                self._release_at = now
            self.commands.put(("trigger_down" if is_down else "trigger_up", now))
            self._wake.set()
            return

        if event_type == Quartz.kCGEventKeyDown:
            keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            if self.trigger in KEY_TRIGGERS and keycode == KEY_TRIGGERS[self.trigger]:
                # A key that is held down repeats itself; only the first one is a press.
                if not Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventAutorepeat):
                    self.commands.put(("trigger_down", now))
                    self._wake.set()
            elif keycode == KEY_ESC or self.trigger in MODIFIER_TRIGGERS:
                self._other_at = now
                if self.state == RECORDING or self._starting:
                    self.commands.put(("cancel", now))
            return

        if event_type == Quartz.kCGEventKeyUp:
            if self.trigger in KEY_TRIGGERS:
                keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
                if keycode == KEY_TRIGGERS[self.trigger]:
                    self._release_at = now
                    self.commands.put(("trigger_up", now))

    # -- worker ------------------------------------------------------------- #

    def _worker(self) -> None:
        while True:
            command, stamp = self.commands.get()
            try:
                if command == "trigger_down":
                    self._begin(stamp)
                elif command == "trigger_up":
                    self._end(stamp)
                elif command == "cancel":
                    self._cancel()
            except Exception as exc:  # noqa: BLE001
                log(f"error: {exc}")
                play(self.cfg, SOUND_ERROR)
                notify("Whisper error", str(exc)[:120], self.cfg)
                self._cancel()
            self._show(self.state)
            if self.recorder.wedged:
                self._restart("The microphone got stuck, so Whisper is restarting.")

    def _show(self, state: str) -> None:
        if self.hud is not None:
            with self._show_lock:  # (the worker and the processor both come here)
                state = self.state
                busy = state == BUSY or self.jobs.unfinished_tasks > 0
                mode = "starting" if self._starting else "listening" if state == RECORDING else "working" if busy else None
                self.hud.set(mode)

    def _warn(self, key: str, title: str, message: str, pane: str | None = None) -> None:
        """Tell the user about a problem they have to fix themselves, at most once per 10 minutes."""
        now = time.monotonic()
        if now - self._warned.get(key, -1e9) < 600:
            return
        self._warned[key] = now
        notify(title, message, self.cfg)
        if pane:
            open_settings(pane)

    def _icon_check(self) -> None:
        """Say in the log whether the menu-bar microphone can be seen, whenever that changes: macOS
        hides an icon that finds no room beside the notch without a word. Asked at the start and
        after every take (someone is at the Mac then, and no app in full screen is likely)."""
        ui, menu = getattr(self, "ui", None), self.menu
        if ui is None or menu is None or not hasattr(menu, "where"):
            return

        def look() -> None:
            where = menu.where()
            if where.split(" ")[0] != self._icon_state:
                self._icon_state = where.split(" ")[0]
                log(f"menu bar: the microphone icon is {where}")

        ui.on_main(look)

    def _voice_levels(self, kind: str) -> list:
        """How loud the last real dictations were on this kind of microphone (from the numbers kept
        on this Mac, so it is known again after a restart)."""
        if self._levels is None:
            self._levels = {}
            for row in self.stats.rows(last=400, outcome="typed"):
                if row.get("words", 0) >= 4 and isinstance(row.get("level"), float) and row["level"] > 0:
                    self._levels.setdefault(row.get("mic", "other"), []).append(row["level"])
        levels = self._levels.setdefault(kind, [])
        del levels[:-30]
        return levels

    def _voice_bar(self) -> float:
        """How loud a frame must be to count as voice in a short take on the microphone in use
        (see holds_voice). 0: not known for this microphone yet, so short takes are not checked."""
        kind = mic_kind(self.recorder.device)
        levels = self._voice_levels(kind)
        if len(levels) >= 5:
            return min(max(VOICE_SHARE * float(np.median(levels)), 0.004), 0.03)
        return VOICE_BAR if kind == "builtin" else 0.0

    def _missed(self, seconds: float, sound: bool, why: str = "", action: str = "") -> None:
        """A take ends with nothing typed: show it (and say it) instead of just vanishing.
        sound=True: there was something to type and it did not arrive, so the island says so in words."""
        if seconds < 0.4:  # a brush of the key, not a dictation
            return
        if self.hud is not None:
            if sound:
                self.hud.flash("missed", 4.0 if action else 2.6, text=why or "Didn't catch that — try again", action=action)
            else:
                self.hud.flash("missed", 1.2)
        if sound:
            play(self.cfg, SOUND_MISSED)

    def _dead_mic(self, seconds: float) -> None:
        # (a click on "Switch" opens the menu, where the microphone is picked)
        self._missed(seconds, sound=True, why=f"No sound from {self.recorder.device}",
                     action="Switch" if self.menu is not None else "")
        self.stats.add(outcome="dead_mic", v=VERSION, audio=seconds, mic=mic_kind(self.recorder.device))
        self._dead_takes += 1
        if self._dead_takes >= 2:
            self._warn("mic", "Whisper hears no sound",
                       "Check the microphone under System Settings > Sound > Input.")

    def _press_ended(self, stamp: float) -> tuple[float, str] | None:
        """What ended the key press that began at `stamp`, if anything: (when, "released" | "key").
        "key": another key was pressed while the trigger was down (a shortcut, not a dictation)."""
        ends = [(at, why) for at, why in ((self._release_at, "released"), (self._other_at, "key")) if at >= stamp]
        return min(ends) if ends else None

    def _begin(self, stamp: float) -> None:
        if self.state != IDLE:
            return
        if self._press_ended(stamp):  # over before we got to it
            self._gave_up(stamp, None)
            return
        # The pill shows at once on key press, dimmed. It turns red, and the start sound plays, only
        # when the microphone really delivers sound (150-350 ms later, longer on Bluetooth), so the
        # first word is not spoken into a microphone that is still opening, or into a dead one.
        self._starting_since = time.monotonic()
        self._starting = True
        self._mic_lost = False  # (a take cancelled just as its microphone went leaves this set)
        self._show(self.state)
        opened = None
        try:
            if not self.recorder.ready(lambda: self._press_ended(stamp)):
                if not self.recorder.wedged:  # the key was let go while the last take's microphone was still closing
                    self._gave_up(stamp, None)
                return
            if self._press_ended(stamp):
                self._gave_up(stamp, None)
                return
            try:
                self.recorder.start()
            except Exception as exc:  # noqa: BLE001
                log(str(exc))
                notify("Microphone unavailable", str(exc)[:120], self.cfg)
                open_settings("microphone")
                self.state = IDLE
                return
            opened = time.monotonic()

            lang = self.engines.language
            self.chunker = None
            if self.cfg["model"].get("live_chunking", True) and not self._loading:
                self.chunker = LiveChunker(
                    lambda seg, _lang=lang: self.engines.listen(seg, _lang, rescue=False),
                    in_rate=TARGET_SAMPLE_RATE,  # (the recorder hands its blocks over at 16 kHz)
                    min_s=float(self.cfg["model"].get("chunk_min_seconds", 15.0)),
                    pause_s=float(self.cfg["model"].get("chunk_pause_seconds", 0.45)),
                    max_s=float(self.cfg["model"].get("chunk_max_seconds", 30.0)),
                )
                self.recorder.on_chunk = self.chunker.feed

            if not self._mic_live(stamp, opened):
                self._gave_up(stamp, opened)
                return
            self.pressed_at = stamp
            self.state = RECORDING
        except Exception:
            if opened is not None:  # never leave a microphone open behind an error
                self._discard()
            raise
        finally:
            self._starting = False
        self._show(RECORDING)
        play(self.cfg, SOUND_START)
        log(f"listening… (mic on after {time.monotonic() - stamp:.2f}s)")

        # Pre-warm cloud connections while the user is talking (zero post-release TLS wait).
        self.engines.warm_for(lang)
        if self.cleaner is not None and hasattr(self.cleaner, "warm") and time.monotonic() >= self._fix_off_until:
            threading.Thread(target=self.cleaner.warm, daemon=True).start()

    def _mic_live(self, stamp: float, opened: float) -> bool:
        """Wait, pill dimmed, until the open microphone delivers sound. False when the key was let
        go or another key was pressed before that (a brush, a shortcut), or when no sound comes."""
        up_polls = 0
        while not self._press_ended(stamp):
            live = self.recorder.live.wait(0.05)
            if self._press_ended(stamp):
                break
            # Our own typing (the take before this one) upsets the system's idea of which keys are
            # down, so while that can happen only the real key-up event counts (see _watchdog too).
            typing = self.jobs.unfinished_tasks > 0 or self.typed_at >= stamp
            up_polls = 0 if typing or self._trigger_held() else up_polls + 1
            if up_polls >= 2:  # let go, and the key-up event was missed
                self._release_at = time.monotonic()
                break
            if live and up_polls == 0:
                return True
            if live:
                time.sleep(0.03)  # the key looks up: look once more before believing it
            elif time.monotonic() - opened > MIC_LIVE_WAIT_S:
                break
        return False

    def _gave_up(self, stamp: float, opened: float | None) -> None:
        """The key press ended, or no sound came, before the microphone was on. Nothing was
        recorded: say so when the press was long enough to have been a dictation."""
        now = time.monotonic()
        at, why = self._press_ended(stamp) or (now, "")
        held = at - stamp
        dead = opened is not None and not self.recorder.live.is_set() and now - opened >= MIC_DEAD_S
        if opened is not None:
            self._discard()
        if dead:
            self.recorder.stale = True
        if why == "key":  # Option plus another key: a shortcut, not a dictation
            return
        if dead:
            log(f"the microphone sent no sound in {now - opened:.1f}s; nothing recorded")
            self._dead_mic(held)
        elif held >= 0.3:  # shorter is a brush of the key: not worth a line
            log(f"the key was let go after {held:.2f}s, before the microphone was on; nothing recorded")
            if held >= 0.8:  # long enough to have been a dictation
                self._missed(held, sound=True)

    def _discard(self) -> None:
        """Stop recording and throw the take away."""
        self.recorder.on_chunk = None
        if self.chunker is not None:
            self.chunker.cancel()
            self.chunker = None
        self.recorder.stop()

    def _end(self, stamp: float) -> None:
        if self.state != RECORDING:
            return
        held = stamp - self.pressed_at
        # Let go in the middle of a word (1 take in 14, measured)? Listen on until the voice stops.
        tail_until = time.monotonic() + TAIL_MAX_S
        # (a Bluetooth microphone hands its sound over in blocks of 0.1 s and more: between two of
        # them a voice that goes on must not look like silence)
        block = getattr(self.recorder, "cycle", 0) / max(getattr(self.recorder, "rate", 0), 1)
        quiet = max(TAIL_QUIET_S, 1.5 * block)
        while self.recorder.voiced(quiet) and time.monotonic() < tail_until and not self._mic_lost:
            time.sleep(0.01)
        self.recorder.on_chunk = None
        with self._ending:  # a Quit in this very moment waits for the safety copy (see _save_open_take)
            audio = self.recorder.stop(wait=False)
            extra = {"glitches": self.recorder.glitches, "lost": self._mic_lost}
            self._mic_lost = False
            play(self.cfg, SOUND_STOP)
            self.state = IDLE
            chunker, self.chunker = self.chunker, None
            lang = self.engines.language
            short = held < float(self.cfg["hotkey"]["min_seconds"]) or audio.size == 0
            kept = None if short else self.pending.save(audio, lang)  # a crash or restart from here on can't lose the take
            if kept is not None:
                self._in_flight.add(kept)
        if short:
            if chunker is not None:
                chunker.cancel()
            if audio.size:  # a tap: said in the log, or a "listening…" line with nothing after it looks like a hang
                log(f"the key was let go after {held:.2f}s: too short for a dictation")
            if audio.size == 0 and held >= 1.0:  # cannot happen after _mic_live, but never be silent
                log(f"the microphone sent no sound at all in {held:.1f}s")
                self.recorder.stale = True
                self._dead_mic(held)
            return
        self.jobs.put(("take", audio, self.recorder.rate, chunker, lang, kept, extra))

    def _processor(self) -> None:
        while True:
            job = self.jobs.get()
            self.job_since = time.monotonic()
            self._show(self.state)
            try:
                if job[0] == "take":
                    _, audio, rate, chunker, lang, kept, extra = job
                    try:
                        if self._process(audio, rate, chunker, lang, extra) is not False:
                            self.pending.done(kept)  # not read (False, or an error): it stays, and the next start tries again
                    finally:
                        self._in_flight.discard(kept)
                elif job[0] == "again":
                    self._type_again(job[1])
                elif job[0] == "recover":
                    self._recover(job[1])
            except Exception as exc:  # noqa: BLE001
                log(f"error: {exc}")
                play(self.cfg, SOUND_ERROR)
                notify("Whisper error", str(exc)[:120], self.cfg)
                if job[0] == "take" and self.hud is not None:
                    self.hud.flash("missed", 4.0, text="Something went wrong — the recording is kept")
            finally:
                self.job_since = None
                self.jobs.task_done()
                self._show(self.state)

    def type_again(self, item_id: str) -> None:
        """Menu bar: type an earlier dictation once more, into whatever has the cursor now."""
        self.jobs.put(("again", item_id))

    def _type_again(self, item_id: str) -> None:
        item = self.history.get(item_id)
        if item is None or not self.cfg["output"]["paste"]:
            return
        log(f"typing an earlier dictation again ({item['words']} words)")
        self.typed_at = time.monotonic()
        paste_text(item["text"], self.cfg)
        self.typed_at = time.monotonic()
        if not can_type():
            self._missed(1.0, sound=True, why="Couldn't type it — it's kept in the menu")
        elif self.hud is not None:
            self.hud.flash("done", 1.0, words=item["words"])

    def _recover(self, leftovers: list) -> None:
        """Takes an earlier run did not finish (crash, restart, update): into the history, not typed
        (the cursor is somewhere else by now). Kept there even when the history is switched off:
        they have nowhere else to go."""
        saved = 0
        for path in leftovers:
            trying = None
            try:
                trying, audio, lang = self.pending.load(path)  # (one at a time: a take that kills Whisper costs only itself)
                prepared = prepare_audio(audio)
                text = ""
                if prepared is not None:
                    text, _ = self.engines.listen(prepared, lang if lang in LANGUAGES else "auto")
                if text and not is_hallucination(text) and self.history.add(text, app="", language=lang, force=True):
                    saved += 1
                self.pending.done(trying)
            except Exception as exc:  # noqa: BLE001
                log(f"a dictation left over from an earlier run could not be finished ({type(exc).__name__}); it is kept")
                self.pending.later(trying or path)
        if saved:
            log(f"finished {saved} dictation(s) left over from an earlier run; they are in the menu")
            if self.hud is not None:
                self.hud.flash("note", 5.0, text=f"Recovered {saved} dictation{'s' if saved > 1 else ''} — in the menu")

    def _process(self, raw_audio: np.ndarray, rate: int, chunker: LiveChunker | None, lang: str,
                 extra: dict | None = None) -> None:
        started = time.monotonic()
        extra = extra or {}
        seconds = raw_audio.size / TARGET_SAMPLE_RATE
        peak = float(np.max(np.abs(raw_audio))) if raw_audio.size else 0.0
        audio = prepare_audio(raw_audio)
        bar = self._voice_bar() if audio is not None and seconds < SHORT_TAKE_S else 0.0
        if audio is None or (bar and not holds_voice(raw_audio, bar)):
            if chunker is not None:
                chunker.cancel()
            if self.history.enabled:
                clip = (None, raw_audio, rate, "<dropped: no speech>", lang, self.recorder.device)
                threading.Thread(target=keep_clip, args=clip, daemon=True).start()
            if audio is None:
                log(f"no speech detected ({seconds:.1f}s, loudest sound {peak:.4f})")
            else:  # a tap, or a hold with nothing said: no engine gets to make a word of it
                log(f"no voice in this {seconds:.1f}s key press (loudest sound {peak:.4f}); nothing typed")
                self.stats.add(outcome="no_voice", v=VERSION, audio=seconds, mic=mic_kind(self.recorder.device),
                               level=speech_level(raw_audio), bar=bar)
            if peak < DEAD_MIC_PEAK and seconds >= 1.0:
                self.recorder.stale = True
                self._dead_mic(seconds)
            else:
                self._missed(seconds, sound=False)
            return
        self._dead_takes = 0

        text = ""
        chunk_count = 0
        complete = True
        redo_kind = fix_kind = "none"
        front_then = front_app()
        if chunker is not None:
            chunked_text, chunk_count = chunker.finish(timeout=15.0)
            if chunked_text:
                text = chunked_text

        if not text:
            chunk_count = 0
            text, complete = self.engines.listen(audio, lang)

        if text and is_hallucination(text):
            log(f"ignored a stock phrase ({len(text.split())} words): not what was said")
            text = ""

        # Dutch: Parakeet is fast but mishears Dutch words; redo the take on the better Dutch engine.
        # Everything after the local engine (Dutch redo, grammar fix) is a bonus that must fit in
        # one budget counted from the moment the key was let go; past it, the best text so far is
        # typed. The local engine always gets at least 1.2 s of it left.
        local_s = time.monotonic() - started
        budget = max(min(6.0, 3.0 + 0.06 * seconds), local_s + 1.2)
        detected = lang if lang in ("en", "nl") else text_language(text)
        if text and detected == "nl" and self.engines.active_engine_name(lang) == "parakeet":
            redo_for = min(2.5 + 0.1 * audio.size / TARGET_SAMPLE_RATE, budget - local_s - 0.4)
            better = self.engines.redo_dutch(audio, deadline=redo_for)
            if better and not is_hallucination(better):
                redo_kind = store.change_kind(text, better)
                text, complete = better, True

        speech_s = time.monotonic() - started
        fix_s = 0.0
        raw_heard = text
        fix_lang = text_language(text) if lang == "auto" else lang
        if fix_lang not in ("en", "nl"):
            fix_lang = None if lang == "auto" else lang
        late: dict = {}  # filled by a grammar fix that arrives after its text was typed
        if (text and self.cleaner is not None and self.cfg["cleanup"].get("enabled", True)
                and self._needs_cleanup(text, fix_lang or lang)):
            fix_started = time.monotonic()
            left = budget - (fix_started - started)
            if left >= 0.3:
                text = self._fix(text, fix_lang, limit=left, late=late)
                fix_s = time.monotonic() - fix_started
                fix_kind = store.change_kind(raw_heard, text)
            else:
                fix_kind = "skipped"
                log(f"no time left for the grammar fix ({left:.1f}s); typed as heard")

        text = store.clean(text)
        # Save clip asynchronously off the critical path (never while the history is switched off).
        if self.history.enabled:
            clip = (audio, raw_audio, rate, raw_heard, lang, self.recorder.device)
            threading.Thread(target=keep_clip, args=clip, daemon=True).start()

        numbers = dict(v=VERSION, audio=seconds, lang=fix_lang or lang, stt=speech_s, fix=fix_s,
                       chunks=chunk_count, redo=redo_kind, fixed=fix_kind, complete=complete,
                       mic=mic_kind(self.recorder.device), glitches=int(extra.get("glitches", 0)),
                       lost=bool(extra.get("lost")))
        if not text:
            log("nothing transcribed" if complete else "nothing transcribed, although there was speech in the take")
            self._missed(seconds, sound=not complete)
            self.stats.add(outcome="nothing" if complete else "missed", **numbers)
            return complete  # speech that no engine could read: the sound is kept for the next start

        total_s = time.monotonic() - started
        words = len(text.split())
        notes = f" [{chunk_count} chunks]" if chunk_count > 1 else ""
        if not complete:
            notes += " [some speech may be missing]"
        if extra.get("glitches"):
            notes += f" [the audio system dropped sound {extra['glitches']} time(s)]"
        front_now = front_app()
        # Kept before it is typed: whatever happens to the keystrokes, the words are not lost.
        try:
            item = self.history.add(text, app=front_now, language=fix_lang or lang)
        except Exception as exc:  # noqa: BLE001 - the history must never stand between a take and its typing
            log(f"could not keep this dictation in the menu ({type(exc).__name__})")
            item = None
        if item is not None:
            late["item"] = item["id"]
            if "text" in late:  # the fix came in between
                self.history.update(item["id"], late["text"])
        outcome = "typed"
        if self.cfg["output"]["paste"]:
            log(f"{total_s:.2f}s (stt {speech_s:.2f} + fix {fix_s:.2f}){notes}  {words} words")
            self.typed_at = time.monotonic()
            paste_text(text, self.cfg)
            self.typed_at = time.monotonic()
            if not can_type():  # macOS drops every keystroke without a word
                log("could not type that: the Accessibility permission is off")
                outcome = "not_typed"
                self._missed(max(seconds, 0.8), sound=True,
                             why="Couldn't type it — it's kept in the menu" if item is not None else "Couldn't type it")
                self._warn("typing", "Whisper can't type",
                           "Turn on Whisper under Privacy & Security > Accessibility.", "accessibility")
            elif extra.get("lost"):  # typed, but the take was cut short: say so
                self._missed(max(seconds, 0.8), sound=True, why="The microphone stopped — part was typed",
                             action="Switch" if self.menu is not None else "")
            elif self.hud is not None:
                self.hud.flash("done", 1.0, words=words)
        elif not LOG_TO_FILE:  # (--no-paste in a terminal; never into the log file)
            print(text, flush=True)
        self._icon_check()
        level = speech_level(raw_audio)  # (after the typing: nobody waits for this)
        if words >= 4:  # a real dictation: this is how loud this person speaks into this microphone
            self._voice_levels(numbers["mic"]).append(level)
        self.stats.add(outcome=outcome, total=total_s, words=words, moved=bool(front_then and front_now != front_then),
                       level=level, **numbers)

    def _fix(self, text: str, fix_lang: str | None, limit: float | None = None, late: dict | None = None) -> str:
        """Grammar fix with a deadline: a slow fixer must never hold the text back.
        Cloud fixer: past the deadline the text is typed as heard and the fixer rests for 30 s,
        unless its answer still arrives (one slow answer is no reason to rest; two in a row are).
        Local model: it stops working on a take at the deadline; when that happens twice in a
        row, takes that long or longer are typed as heard right away for 10 minutes."""
        words = len(text.split())
        local = hasattr(self.cleaner, "timeout")
        budget = min(8.0, 2.0 + 0.06 * words) if local else min(5.0, 2.0 + 0.025 * words)
        squeezed = limit is not None and limit < budget  # the Dutch redo used up most of the take's time
        if limit is not None:
            budget = max(0.3, min(budget, limit))
        now = time.monotonic()
        if now < self._fix_off_until:
            return text
        if local:
            too_long, since = self._fix_too_long
            if words >= too_long and now - since < 600:
                return text
            self.cleaner.timeout = budget
        out: dict = {}

        def run() -> None:
            try:
                out["text"] = self.cleaner.fix(text, language=fix_lang)
            except Exception as exc:  # noqa: BLE001
                out["error"] = exc
                return
            if out.get("late") and out["text"] != text:
                self._fix_off_until = 0.0  # slow this once, but it works: no need to rest
            if out.get("improve") and late is not None and out["text"] != text:
                late["text"] = out["text"]  # typed as heard already: the menu gets the better version
                if "item" in late:
                    self.history.update(late["item"], out["text"])

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(budget + (0.5 if local else 0.0))
        if "text" in out:
            self._fix_misses = 0
            if local and getattr(self.cleaner, "timed_out", False) and squeezed:
                log(f"the grammar fix had only {budget:.1f}s left; typed as heard")  # not the fixer's fault
            elif local and getattr(self.cleaner, "timed_out", False):
                if self._fix_slow:
                    self._fix_too_long = (max(words, self._fix_slow), time.monotonic())
                self._fix_slow = words
                log(f"grammar fix needs more than {budget:.0f}s for {words} words; typed as heard")
            else:
                self._fix_slow = 0
            return out["text"]
        out["improve"] = True
        if squeezed and "error" not in out:  # not the fixer's fault: no rest, and its answer still improves the menu's copy
            log(f"the grammar fix had only {budget:.1f}s left; typed as heard")
            return text
        self._fix_misses += 1
        self._fix_off_until = time.monotonic() + 30
        if self._fix_misses < 2:
            out["late"] = True
            if out.get("text", text) != text:  # the answer came in this very moment
                self._fix_off_until = 0.0
        problem = f"failed ({out['error']})" if "error" in out else f"slower than {budget:.1f}s"
        log(f"grammar fix {problem}; typed as heard")
        return text

    def _needs_cleanup(self, text: str, lang: str = "en") -> bool:
        if not self.cfg["cleanup"].get("skip_short_takes", True):
            return True
        if lang == "nl" and text_language(text) == "en":
            return True  # e.g. "Open the app." when Dutch is selected
        words = text.split()
        if len(words) > int(self.cfg["cleanup"].get("skip_words", 6)):
            return True
        if re.search(r"\b(um+|uh+|erm|eh+|ehm|hmm|like|you know|nou ja|zeg maar|dus|gewoon)\b", text, re.I):
            return True
        # Repeated adjacent words (stutters like "the the", "a a")
        lowered = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in words]
        if any(a and a == b for a, b in zip(lowered, lowered[1:])):
            return True
        # Near-miss of any dictionary name (e.g. "clawed" -> "Claude" = 0.667)
        for bare in lowered:
            if len(bare) < 4:
                continue
            for name in self.cfg["model"].get("dictionary") or []:
                low = str(name).lower()
                if bare != low and SequenceMatcher(None, bare, low).ratio() >= 0.62:
                    return True
        return False

    def _cancel(self) -> None:
        if self.state == RECORDING:
            lasted = time.monotonic() - self.state_since
            self._discard()
            log(f"cancelled after {lasted:.1f}s")
            if lasted >= 1.0:  # a dictation in progress was thrown away (another key, Esc): say so
                self._missed(lasted, sound=True)
        self.state = IDLE


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #

def can_tap_keyboard() -> bool:
    mask = Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
    tap = Quartz.CGEventTapCreate(
        Quartz.kCGSessionEventTap, Quartz.kCGHeadInsertEventTap,
        Quartz.kCGEventTapOptionListenOnly, mask, lambda *_: None, None,
    )
    if tap is None:
        return False
    Quartz.CFMachPortInvalidate(tap)
    return True


def host_app() -> str:
    pid = os.getpid()
    try:
        for _ in range(12):
            out = subprocess.run(["ps", "-o", "ppid=,comm=", "-p", str(pid)],
                                 capture_output=True, text=True).stdout.strip()
            parts = out.split(None, 1)
            if len(parts) != 2:
                break
            parent, command = parts
            if ".app/Contents/MacOS/" in command:
                return Path(command).name
            pid = int(parent)
            if pid <= 1:
                break
    except Exception:  # noqa: BLE001
        pass
    return "your terminal app"


def doctor(cfg: dict) -> int:
    from parakeet import find_libparakeet
    ok = True
    print("\nwhisper doctor\n" + "=" * 40)
    print(f"run from    : {host_app()}")
    lib = find_libparakeet()
    pmodel = Path(cfg["model"]["parakeet_path"])
    pmodel = pmodel if pmodel.is_absolute() else ROOT / pmodel
    print(f"parakeet lib: {lib or 'MISSING'}")
    print(f"parakeet mdl: {pmodel.name} ({pmodel.stat().st_size / 1e6:.0f} MB)" if pmodel.exists() else f"MISSING -> {pmodel}")
    print(f"ffmpeg      : {find_ffmpeg() or 'MISSING'}")
    try:
        print(f"microphone  : {sd.query_devices(kind='input')['name']}")
    except Exception as exc:  # noqa: BLE001
        print(f"microphone  : ERROR {exc}")
        ok = False
    keyboard = can_tap_keyboard()
    print(f"keyboard    : {'granted' if keyboard else 'NOT granted'}")
    ok &= bool(keyboard)
    print("=" * 40)
    print("ok" if ok else "fix the items above, then run ./whisper")
    return 0 if ok else 1


def hud_demo() -> int:
    """Show the island's states one after the other:  ./whisper --hud-demo"""
    import math
    import hud as ui
    app = ui.ensure_app()
    t0 = time.monotonic()
    island = ui.Island(lambda: abs(math.sin((time.monotonic() - t0) * 3)) * 0.8)
    island.tag = "EN"

    def show() -> None:
        for mode, seconds in (("starting", 1.0), ("listening", 3.0), ("working", 2.0)):
            island.set(mode)
            time.sleep(seconds)
        island.set(None)
        island.flash("done", 1.2, words=12)
        time.sleep(1.8)
        island.flash("missed", 3.0, text="No sound from the microphone", action="Switch")
        time.sleep(3.8)
        ui.stop(app)

    threading.Thread(target=show, daemon=True).start()
    ui.run(app)
    return 0


def main() -> int:
    global LOG_TO_FILE
    parser = argparse.ArgumentParser(description="instant hold-to-talk dictation")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--doctor", action="store_true")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--devices", action="store_true")
    parser.add_argument("--no-paste", action="store_true")
    parser.add_argument("--hud-demo", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.no_paste:
        cfg["output"]["paste"] = False
    if args.devices:
        print(sd.query_devices())
        return 0
    if args.doctor:
        return doctor(cfg)
    if args.hud_demo:
        return hud_demo()
    if args.file:
        audio, rate = read_wav(args.file)
        engines = Engines(cfg)
        engines.start()
        try:
            text = engines.transcribe_samples(resample(audio, rate))
        finally:
            engines.stop()
        print(text)
        if cfg["output"]["paste"] and text:
            paste_text(text, cfg)
        return 0

    # Only the app itself writes to the log file: `--file x.wav | less` must never put text there.
    if not sys.stdout.isatty() and os.environ.get("WHISPER_NO_LOG") is None:
        log_file = open(Path.home() / "Library" / "Logs" / "whisper.log", "a", buffering=1)
        sys.stdout = sys.stderr = log_file
        LOG_TO_FILE = True
    WhisperApp(apply_settings(cfg)).run()
    end_now(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())

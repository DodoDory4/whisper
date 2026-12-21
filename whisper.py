#!/usr/bin/env python3
"""
Whisper — instant hold-to-talk dictation for macOS.

    STT     : Local Parakeet TDT 0.6B v3 (Metal GPU, ~0.1s) or Opus-compressed ElevenLabs Scribe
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
from CoreFoundation import (
    CFRunLoopAddSource,
    CFRunLoopGetCurrent,
    CFRunLoopRunInMode,
    kCFRunLoopCommonModes,
    kCFRunLoopDefaultMode,
)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.toml"
STATE_PATH = ROOT / ".whisper-state.json"
LANGUAGES = {"auto": "Auto (English / Nederlands)", "en": "English", "nl": "Nederlands"}
TARGET_SAMPLE_RATE = 16000

SOUND_START = "/System/Library/Sounds/Tink.aiff"
SOUND_STOP = "/System/Library/Sounds/Pop.aiff"
SOUND_ERROR = "/System/Library/Sounds/Basso.aiff"

KEY_ESC = 53
MODIFIER_TRIGGERS = {
    "right_option": (61, "kCGEventFlagMaskAlternate"),
    "left_option": (58, "kCGEventFlagMaskAlternate"),
    "right_command": (54, "kCGEventFlagMaskCommand"),
    "right_control": (62, "kCGEventFlagMaskControl"),
    "fn": (63, "kCGEventFlagMaskSecondaryFn"),
}
KEY_TRIGGERS = {"f13": 105, "f14": 107, "f15": 113, "f16": 106, "f17": 64, "f18": 79, "f19": 80}

WATCHDOG_POLL_S = 0.15
MAX_RECORD_S = 180
OWN_EVENT = 0x4D524D52
MAX_BUSY_S = 60
MIC_CLOSE_TIMEOUT_S = 1.5
MIC_REOPEN_WAIT_S = 3.0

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
        "chunk_min_seconds": 5.0,    # min buffered audio before cutting on a pause
        "chunk_pause_seconds": 0.45, # silence duration that triggers a background chunk
        "chunk_max_seconds": 20.0,   # hard max segment length (cut at quietest dip)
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
    print(f"[whisper] {msg}", flush=True)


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


def play(cfg: dict, sound: str) -> None:
    if not cfg["ui"]["sounds"]:
        return
    subprocess.Popen(["afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def notify(title: str, message: str, cfg: dict | None = None) -> None:
    if cfg is not None and not cfg["ui"]["notifications"]:
        return
    safe_title = title.replace('"', "'")
    safe_message = message.replace('"', "'")
    subprocess.Popen(
        ["osascript", "-e", f'display notification "{safe_message}" with title "{safe_title}"'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def open_settings(pane: str) -> None:
    urls = {
        "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
        "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "input": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
    }
    subprocess.run(["open", urls[pane]], check=False)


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


def resample(samples: np.ndarray, src_rate: int, dst_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    target_len = max(1, int(round(samples.size * dst_rate / src_rate)))
    source_idx = np.linspace(0, samples.size - 1, target_len)
    return np.interp(source_idx, np.arange(samples.size), samples).astype(np.float32)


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


def encode_opus(samples: np.ndarray, rate: int = TARGET_SAMPLE_RATE) -> tuple[bytes, str, str]:
    """Compress float32 mono PCM to 16 kbps Ogg/Opus (~16x smaller than WAV)."""
    ffmpeg = find_ffmpeg()
    if ffmpeg:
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
TRIM_END_S = 0.05
FRAME = TARGET_SAMPLE_RATE // 50  # 20 ms
MIN_PEAK = 0.004
MIN_RMS = 0.001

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
    if re.match(r"ondertitel\w* (door|ingevoegd)\b", key) or "amaraorg" in key.replace(" ", ""):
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
              text: str, language: str, keep: int = 30) -> None:
    try:
        CLIPS_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        write_wav(CLIPS_DIR / f"{stamp}-raw.wav", raw_audio)
        if sent_audio is not None:
            write_wav(CLIPS_DIR / f"{stamp}-sent.wav", sent_audio)
        peak = float(np.max(np.abs(raw_audio))) if raw_audio.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(raw_audio)))) if raw_audio.size else 0.0
        try:
            dev_name = str(sd.query_devices(kind="input")["name"])
        except Exception:  # noqa: BLE001
            dev_name = "unknown"
        info = {
            "text": text, "language": language, "mic_rate": mic_rate, "device": dev_name,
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
        STATE_PATH.write_text(json.dumps(state))
    except OSError as exc:
        log(f"could not save settings: {exc}")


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
        self.last_used = time.monotonic()

    def _close_locked(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:  # noqa: BLE001
                pass
            self.conn = None

    def warm(self) -> None:
        with self.lock:
            if self.conn is None or self.conn.sock is None or (time.monotonic() - self.last_used > 45.0):
                try:
                    self._open_locked()
                except OSError:
                    self._close_locked()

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
                    self.last_used = time.monotonic()
                    status = resp.status
                except (OSError, http.client.HTTPException):
                    self._close_locked()
                    if attempt == 2:
                        raise
                    continue
            data = json.loads(raw) if raw else {}
            if status != 200:
                raise RuntimeError(f"ElevenLabs {status}: {str(data)[:120]}")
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
        if self.scribe is not None and (
            self.active_engine_name(language) == "elevenlabs" or self.cfg["model"].get("dutch_engine") == "elevenlabs"
        ):
            threading.Thread(target=self.scribe.warm, daemon=True).start()

    def redo_dutch(self, samples: np.ndarray, deadline: float) -> str:
        """Re-transcribe a Dutch take on Scribe (clearly better Dutch than Parakeet).
        Returns "" when off, failing, or slower than the deadline, so the caller keeps Parakeet's text."""
        if self.scribe is None or self.cfg["model"].get("dutch_engine") != "elevenlabs":
            return ""
        out: dict = {}

        def run() -> None:
            try:
                out["text"] = self.scribe.transcribe_samples(samples, "nl")
            except Exception as exc:  # noqa: BLE001
                out["error"] = exc

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(deadline)
        if "error" in out:
            log(f"Scribe (Dutch) failed ({out['error']}); keeping Parakeet's text")
        elif worker.is_alive():
            log(f"Scribe (Dutch) slower than {deadline:.1f}s; keeping Parakeet's text")
        text = out.get("text", "")
        if text and text[-1].isalnum():
            text += "."
        return text

    def transcribe_samples(self, samples: np.ndarray, language: str | None = None) -> str:
        lang = language or self.language
        order = []
        first = self.active_engine_name(lang)
        order.append(first)
        for cand in ("parakeet", "elevenlabs", "local"):
            if cand not in order:
                order.append(cand)

        for name in order:
            if name == "parakeet" and self.parakeet is not None:
                try:
                    return clean_transcript(self.parakeet.transcribe(samples))
                except Exception as exc:  # noqa: BLE001
                    log(f"parakeet failed ({exc}); falling back")
            elif name == "elevenlabs" and self.scribe is not None:
                try:
                    return self.scribe.transcribe_samples(samples, lang)
                except Exception as exc:  # noqa: BLE001
                    log(f"ElevenLabs failed ({exc}); falling back")
            elif name == "local" and self.whisper.available():
                try:
                    return self.whisper.transcribe_samples(samples, lang)
                except Exception as exc:  # noqa: BLE001
                    log(f"local Whisper failed ({exc})")
        return ""


class LiveChunker:
    """Background pause-aware chunker: transcribes completed speech segments while
    the user is still talking, so even a 72-second ramble finishes in ~0.1-0.2s after release."""

    def __init__(self, transcribe_fn, in_rate: int,
                 min_s: float = 5.0, pause_s: float = 0.45, max_s: float = 20.0):
        self.transcribe_fn = transcribe_fn
        self.in_rate = int(in_rate) if int(in_rate) > 0 else TARGET_SAMPLE_RATE
        self.min_samples = int(min_s * TARGET_SAMPLE_RATE)
        self.pause_frames = max(5, int(pause_s / 0.02))
        self.max_samples = int(max_s * TARGET_SAMPLE_RATE)
        self.overlap_keep = int(0.15 * TARGET_SAMPLE_RATE)

        self._raw_buf = np.zeros(0, dtype=np.float32)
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
                        txt = self.transcribe_fn(normalize_audio(seg))
                        if txt and not is_hallucination(txt):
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

            pcm16 = resample(take, self.in_rate, TARGET_SAMPLE_RATE)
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
            if self._raw_buf.size > 0:
                self._pending.append(resample(self._raw_buf, self.in_rate, TARGET_SAMPLE_RATE))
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
        self.on_chunk = None

    def _callback(self, indata, frames, time_info, status) -> None:
        if not self.active:
            return
        self.chunks.append(indata.copy())
        if self.on_chunk is not None:
            try:
                self.on_chunk(indata)
            except Exception:  # noqa: BLE001
                pass
        rms = float(np.sqrt(np.mean(np.square(indata))))
        self.level = min(1.0, (rms * 14) ** 0.6)

    def ready(self) -> bool:
        if self.closing is not None and not self.closing.wait(MIC_REOPEN_WAIT_S):
            self.wedged = True
            log("microphone still not closed; restarting")
            return False
        return True

    def start(self) -> None:
        try:
            self._open()
        except RuntimeError:
            sd._terminate()
            sd._initialize()
            self._open()
            log(f"microphone changed, now using: {sd.query_devices(kind='input')['name']}")

    def _open(self) -> None:
        self.chunks = []
        self.level = 0.0
        self.active = True
        errors = []
        for rate in (48000, 44100, TARGET_SAMPLE_RATE, 32000):
            try:
                stream = sd.InputStream(
                    channels=1, samplerate=rate, dtype="float32", callback=self._callback,
                )
                stream.start()
                self.stream, self.rate = stream, rate
                return
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{rate}Hz: {exc}")
        raise RuntimeError("could not open microphone\n  " + "\n  ".join(errors))

    def stop(self, wait: bool = True) -> np.ndarray:
        self.active = False
        stream, self.stream = self.stream, None
        chunks, self.chunks = self.chunks, []
        self.level = 0.0
        if stream is not None:
            done = threading.Event()

            def close() -> None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
                done.set()

            threading.Thread(target=close, daemon=True).start()
            self.closing = done
            if wait and not done.wait(MIC_CLOSE_TIMEOUT_S):
                log("microphone slow to close; checking again before the next take")
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return resample(np.concatenate(chunks).reshape(-1), self.rate)


# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #

IDLE, RECORDING, BUSY = "idle", "recording", "busy"


class WhisperApp:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.engines = Engines(cfg)
        self.recorder = Recorder()
        self.commands: queue.Queue[tuple[str, float]] = queue.Queue()
        self.state = IDLE
        self._starting = False
        self.pressed_at = 0.0
        self.tap = None
        self._stopping = False
        self._lock = None
        self.hud = None
        self.chunker: LiveChunker | None = None
        self.state_since = time.monotonic()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.jobs: queue.Queue = queue.Queue()
        self.job_since = None
        self.typed_at = 0.0
        self.processor = threading.Thread(target=self._processor, daemon=True)
        self.watchdog = threading.Thread(target=self._watchdog, daemon=True)

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, value: str) -> None:
        if value != getattr(self, "_state", None):
            self.state_since = time.monotonic()
        self._state = value

    def run(self) -> None:
        self._lock = acquire_lock()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self._stop)
        self.thread.start()
        self.processor.start()

        trigger = str(self.cfg["hotkey"]["trigger"]).lower()
        if trigger not in MODIFIER_TRIGGERS and trigger not in KEY_TRIGGERS:
            raise SystemExit(f"unknown trigger {trigger!r}")
        self.trigger = trigger

        self.engines.language = load_language(self.engines.language)
        self.engines.start()
        log(f"speech to text: {self.engines.active_engine_name()} (language={self.engines.language})")

        if not self._install_tap():
            log("no keyboard access — grant Accessibility + Input Monitoring")
            if not os.environ.get("WHISPER_INSTALLING"):  # install.sh retries quietly while she flips the switches
                notify("Whisper needs permission", "Grant Accessibility and Input Monitoring, then restart.")
                open_settings("accessibility")
            raise SystemExit(1)
        try:
            import ctypes as _ct
            _asvc = _ct.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
            _asvc.AXIsProcessTrusted.restype = _ct.c_bool
            _ax = bool(_asvc.AXIsProcessTrusted())
            _im = bool(Quartz.CGPreflightListenEventAccess())
            _en = bool(Quartz.CGEventTapIsEnabled(self.tap)) if self.tap is not None else False
            log(f"permissions: accessibility={'yes' if _ax else 'no'} input_monitoring={'yes' if _im else 'no'} tap_enabled={'yes' if _en else 'no'}")
            if not _im:
                Quartz.CGRequestListenEventAccess()
        except Exception as exc:  # noqa: BLE001
            log(f"permission check error: {exc}")
        self.watchdog.start()

        import hud as ui
        self.app = ui.ensure_app()
        if self.cfg["ui"].get("hud", True):
            try:
                self.hud = ui.Hud(lambda: self.recorder.level)
                self.hud.tag = self.engines.language.upper()
            except Exception as exc:  # noqa: BLE001
                log(f"hud disabled: {exc}")

        self.cleaner = self._init_cleaner()
        try:
            self.menu = ui.MenuBar(LANGUAGES, self.engines.language, self.set_language, self._stop)
        except Exception as exc:  # noqa: BLE001
            log(f"menu bar disabled: {exc}")

        log(f"language: {LANGUAGES.get(self.engines.language, self.engines.language)} (switch in the menu bar)")
        ensure_microphone_access()
        log(f"ready — hold {trigger.replace('_', ' ').title()} and talk")
        log("ctrl-c to quit")

        try:
            while not self._stopping:
                busy = self.hud is not None and self.hud.active
                ui.pump(self.app, 1 / 30 if busy else 0.1)
                if self.hud is not None:
                    try:
                        self.hud.tick()
                    except Exception as exc:  # noqa: BLE001
                        log(f"hud error: {exc}")
        finally:
            log("bye")
            self._remove_tap()
            self.engines.stop()
            if self.cleaner is not None and hasattr(self.cleaner, "stop"):
                self.cleaner.stop()
            if self.recorder.stream is not None:
                self.recorder.stop()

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
        self._stopping = True
        threading.Thread(target=self._force_exit, args=(5.0, 0), daemon=True).start()

    def _force_exit(self, delay: float, code: int) -> None:
        time.sleep(delay)
        log("forcing exit")
        try:
            self.engines.stop()
        except Exception:  # noqa: BLE001
            pass
        if getattr(self, "cleaner", None) is not None and hasattr(self.cleaner, "stop"):
            try:
                self.cleaner.stop()
            except Exception:  # noqa: BLE001
                pass
        os._exit(code)

    def _restart(self, why: str) -> None:
        log(f"restarting: {why}")
        if self.hud is not None:
            self.hud.set(None)
        notify("Whisper restarting", why, self.cfg)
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
            time.sleep(WATCHDOG_POLL_S)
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
                    typed_during_take = self.typed_at >= self.state_since
                    up_polls = 0 if typed_during_take or self._trigger_held() else up_polls + 1
                    if up_polls >= 2:
                        log("watchdog: key is up but still listening; finishing the take")
                        self.commands.put(("trigger_up", now))
                        asked_end_at = now
                    elif age > MAX_RECORD_S:
                        log("watchdog: take too long; finishing it")
                        self.commands.put(("trigger_up", now))
                        asked_end_at = now
                elif now - asked_end_at > 10:
                    self._restart("Whisper got stuck while listening, so it is restarting.")
                busy_for = now - self.job_since if self.job_since else 0
                if busy_for > MAX_BUSY_S:
                    self._restart(f"Whisper was stuck working for {busy_for:.0f} s, so it is restarting.")
            except Exception as exc:  # noqa: BLE001
                log(f"watchdog error: {exc}")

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

    def _handle(self, event_type, event) -> None:
        now = time.monotonic()
        if Quartz.CGEventGetIntegerValueField(event, Quartz.kCGEventSourceUserData) == OWN_EVENT:
            return

        if event_type == Quartz.kCGEventFlagsChanged:
            if self.trigger not in MODIFIER_TRIGGERS:
                return
            keycode, flag_name = MODIFIER_TRIGGERS[self.trigger]
            if Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode) != keycode:
                return
            flags = Quartz.CGEventGetFlags(event)
            is_down = bool(flags & getattr(Quartz, flag_name))
            self.commands.put(("trigger_down" if is_down else "trigger_up", now))
            return

        if event_type == Quartz.kCGEventKeyDown:
            keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            if self.trigger in KEY_TRIGGERS and keycode == KEY_TRIGGERS[self.trigger]:
                self.commands.put(("trigger_down", now))
            elif self.state == RECORDING:
                if keycode == KEY_ESC or self.trigger in MODIFIER_TRIGGERS:
                    self.commands.put(("cancel", now))
            return

        if event_type == Quartz.kCGEventKeyUp:
            if self.trigger in KEY_TRIGGERS:
                keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
                if keycode == KEY_TRIGGERS[self.trigger]:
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
            busy = state == BUSY or self.jobs.unfinished_tasks > 0
            listening = state == RECORDING or self._starting
            self.hud.set("listening" if listening else "working" if busy else None)

    def _begin(self, stamp: float) -> None:
        if self.state != IDLE:
            return
        # Show the pill immediately on key press rather than waiting 150-350 ms
        # for CoreAudio to finish closing/opening the microphone stream.
        self._starting = True
        self._show(RECORDING)
        try:
            if not self.recorder.ready():
                return
            try:
                self.recorder.start()
            except Exception as exc:  # noqa: BLE001
                log(str(exc))
                notify("Microphone unavailable", str(exc)[:120], self.cfg)
                open_settings("microphone")
                self.state = IDLE
                return
            self.state = RECORDING
        finally:
            self._starting = False
        self._show(RECORDING)
        self.pressed_at = stamp
        play(self.cfg, SOUND_START)
        log("listening…")

        lang = self.engines.language
        self.chunker = None
        if self.cfg["model"].get("live_chunking", True):
            self.chunker = LiveChunker(
                lambda seg, _lang=lang: self.engines.transcribe_samples(seg, _lang),
                in_rate=self.recorder.rate,
                min_s=float(self.cfg["model"].get("chunk_min_seconds", 5.0)),
                pause_s=float(self.cfg["model"].get("chunk_pause_seconds", 0.45)),
                max_s=float(self.cfg["model"].get("chunk_max_seconds", 20.0)),
            )
            self.recorder.on_chunk = self.chunker.feed

        # Pre-warm cloud connections while the user is talking (zero post-release TLS wait).
        self.engines.warm_for(lang)
        if self.cleaner is not None and hasattr(self.cleaner, "warm"):
            threading.Thread(target=self.cleaner.warm, daemon=True).start()

    def _end(self, stamp: float) -> None:
        if self.state != RECORDING:
            return
        held = stamp - self.pressed_at
        self.recorder.on_chunk = None
        audio = self.recorder.stop(wait=False)
        play(self.cfg, SOUND_STOP)
        self.state = IDLE
        chunker, self.chunker = self.chunker, None
        lang = self.engines.language
        if held < float(self.cfg["hotkey"]["min_seconds"]) or audio.size == 0:
            if chunker is not None:
                chunker.cancel()
            return
        self.jobs.put((audio, self.recorder.rate, chunker, lang))

    def _processor(self) -> None:
        while True:
            audio, rate, chunker, lang = self.jobs.get()
            self.job_since = time.monotonic()
            self._show(self.state)
            try:
                self._process(audio, rate, chunker, lang)
            except Exception as exc:  # noqa: BLE001
                log(f"error: {exc}")
                play(self.cfg, SOUND_ERROR)
                notify("Whisper error", str(exc)[:120], self.cfg)
            finally:
                self.job_since = None
                self.jobs.task_done()
                self._show(self.state)

    def _process(self, raw_audio: np.ndarray, rate: int, chunker: LiveChunker | None, lang: str) -> None:
        started = time.monotonic()
        audio = prepare_audio(raw_audio)
        if audio is None:
            if chunker is not None:
                chunker.cancel()
            threading.Thread(
                target=keep_clip, args=(None, raw_audio, rate, "<dropped: no speech>", lang), daemon=True
            ).start()
            log("no speech detected")
            return

        text = ""
        chunk_count = 0
        if chunker is not None:
            chunked_text, chunk_count = chunker.finish(timeout=15.0)
            if chunked_text:
                text = chunked_text

        if not text:
            text = self.engines.transcribe_samples(audio, lang)

        if text and is_hallucination(text):
            log(f"ignored noise ({text!r})")
            text = ""

        # Dutch: Parakeet is fast but mishears Dutch words; redo the take on the better Dutch engine.
        detected = lang if lang in ("en", "nl") else text_language(text)
        if text and detected == "nl" and self.engines.active_engine_name(lang) == "parakeet":
            better = self.engines.redo_dutch(audio, deadline=2.5 + 0.1 * audio.size / TARGET_SAMPLE_RATE)
            if better and not is_hallucination(better):
                if better != text:
                    log(f"parakeet: {text}")
                text = better

        speech_s = time.monotonic() - started
        fix_s = 0.0
        raw_heard = text
        fix_lang = text_language(text) if lang == "auto" else lang
        if fix_lang not in ("en", "nl"):
            fix_lang = None if lang == "auto" else lang
        if text and self.cleaner is not None and self._needs_cleanup(text, fix_lang or lang):
            fix_started = time.monotonic()
            text = self.cleaner.fix(text, language=fix_lang)
            fix_s = time.monotonic() - fix_started
            if text != raw_heard:
                log(f"heard: {raw_heard}")

        # Save clip asynchronously off the critical path.
        threading.Thread(
            target=keep_clip, args=(audio, raw_audio, rate, raw_heard, lang), daemon=True
        ).start()

        if not text:
            log("nothing transcribed")
            return

        total_s = time.monotonic() - started
        extra = f" [{chunk_count} chunks]" if chunk_count > 1 else ""
        if self.cfg["output"]["paste"]:
            log(f"{total_s:.2f}s (stt {speech_s:.2f} + fix {fix_s:.2f}){extra}  {text}")
            self.typed_at = time.monotonic()
            paste_text(text, self.cfg)
            self.typed_at = time.monotonic()
        else:
            print(text, flush=True)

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
            self.recorder.on_chunk = None
            if self.chunker is not None:
                self.chunker.cancel()
                self.chunker = None
            self.recorder.stop()
            log("cancelled")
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
    import math
    from hud import Hud
    t0 = time.monotonic()
    hud = Hud(lambda: abs(math.sin((time.monotonic() - t0) * 3)) * 0.8)
    for mode, seconds in (("listening", 3.0), ("working", 2.0), (None, 0.2)):
        hud.set(mode)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1 / 30, False)
            hud.tick()
    return 0


def main() -> int:
    if not sys.stdout.isatty() and os.environ.get("WHISPER_NO_LOG") is None:
        log_file = open(Path.home() / "Library" / "Logs" / "whisper.log", "a", buffering=1)
        sys.stdout = sys.stderr = log_file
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

    WhisperApp(cfg).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

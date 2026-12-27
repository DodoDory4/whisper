"""Local NVIDIA Parakeet TDT 0.6B v3 via whisper.cpp's libparakeet.dylib (Metal GPU).

Zero network, zero WAV I/O, zero subprocess overhead: audio numpy float32 buffers
go straight from RAM into the loaded Metal context (~0.10-0.25 s per take on M4).
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np


class _ParakeetContextParams(ctypes.Structure):
    _fields_ = [
        ("use_gpu", ctypes.c_bool),
        ("gpu_device", ctypes.c_int),
    ]


class _ParakeetFullParams(ctypes.Structure):
    _fields_ = [
        ("strategy", ctypes.c_int),
        ("n_threads", ctypes.c_int),
        ("offset_ms", ctypes.c_int),
        ("duration_ms", ctypes.c_int),
        ("no_context", ctypes.c_bool),
        ("audio_ctx", ctypes.c_int),
        ("new_segment_callback", ctypes.c_void_p),
        ("new_segment_callback_user_data", ctypes.c_void_p),
        ("new_token_callback", ctypes.c_void_p),
        ("new_token_callback_user_data", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("encoder_begin_callback", ctypes.c_void_p),
        ("encoder_begin_callback_user_data", ctypes.c_void_p),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_user_data", ctypes.c_void_p),
    ]


class _ParakeetTokenData(ctypes.Structure):
    """parakeet_token_data (whisper.cpp 1.9.6). Returned by value, so it ends in spare room: a newer
    library that appends fields then writes into the spare room instead of past our buffer."""
    _fields_ = [
        ("id", ctypes.c_int32),
        ("duration_idx", ctypes.c_int),
        ("duration_value", ctypes.c_int),
        ("frame_index", ctypes.c_int),
        ("p", ctypes.c_float),
        ("plog", ctypes.c_float),
        ("t0", ctypes.c_int64),   # token start, in 10 ms units
        ("t1", ctypes.c_int64),   # token end, in 10 ms units
        ("is_word_start", ctypes.c_bool),
        ("_spare", ctypes.c_byte * 64),
    ]


_LOG_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def find_libparakeet() -> str | None:
    candidates = [
        "/opt/homebrew/lib/libparakeet.dylib",
        "/usr/local/lib/libparakeet.dylib",
    ]
    cli = shutil.which("parakeet-cli")
    if cli:
        lib = Path(cli).resolve().parent.parent / "lib" / "libparakeet.dylib"
        candidates.insert(0, str(lib))
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _load_ggml_backends(libparakeet_path: str) -> None:
    """Homebrew ggml >= 1.0 loads Metal/CPU backends dynamically via ggml_backend_load_all()."""
    lib_dir = Path(libparakeet_path).resolve().parent
    for cand in (lib_dir / "libggml.dylib", Path("/opt/homebrew/lib/libggml.dylib"), Path("/usr/local/lib/libggml.dylib")):
        if cand.exists():
            try:
                ggml = ctypes.CDLL(str(cand))
                if hasattr(ggml, "ggml_backend_load_all"):
                    ggml.ggml_backend_load_all()
                return
            except OSError:
                continue


class Parakeet:
    """In-process Metal-accelerated Parakeet TDT 0.6B v3 speech-to-text engine."""

    def __init__(self, model_path: Path, threads: int = 4, use_gpu: bool = True, log=print):
        self.model_path = Path(model_path)
        self.threads = int(threads or 4)
        self.use_gpu = bool(use_gpu)
        self.log = log
        self._lib = None
        self._ctx = None
        self._lock = threading.Lock()
        self._noop_log = _LOG_CB(lambda level, text, ud: None)
        self.mic_free = None      # set by the app: is no microphone open or closing? (see _times_work)
        self._can_time = False    # this library has the functions that tell when each word was spoken
        self._has_times = False   # ... and their answers passed the check on a test phrase
        self._timer = None
        self._warned_times = False
        self.version = ""

    def start(self) -> bool:
        lib_path = find_libparakeet()
        if not lib_path or not self.model_path.exists():
            return False
        try:
            _load_ggml_backends(lib_path)
            lib = ctypes.CDLL(lib_path)
        except OSError as exc:
            self.log(f"parakeet: could not load {lib_path}: {exc}")
            return False

        # Silence noisy ggml / Metal init logs on stderr.
        if hasattr(lib, "parakeet_log_set"):
            lib.parakeet_log_set.argtypes = [_LOG_CB, ctypes.c_void_p]
            lib.parakeet_log_set.restype = None
            lib.parakeet_log_set(self._noop_log, None)

        lib.parakeet_context_default_params.argtypes = []
        lib.parakeet_context_default_params.restype = _ParakeetContextParams

        lib.parakeet_init_from_file_with_params.argtypes = [ctypes.c_char_p, _ParakeetContextParams]
        lib.parakeet_init_from_file_with_params.restype = ctypes.c_void_p

        lib.parakeet_full_default_params.argtypes = [ctypes.c_int]
        lib.parakeet_full_default_params.restype = _ParakeetFullParams

        lib.parakeet_full.argtypes = [
            ctypes.c_void_p,
            _ParakeetFullParams,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.parakeet_full.restype = ctypes.c_int

        lib.parakeet_full_n_segments.argtypes = [ctypes.c_void_p]
        lib.parakeet_full_n_segments.restype = ctypes.c_int

        lib.parakeet_full_get_segment_text.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.parakeet_full_get_segment_text.restype = ctypes.c_char_p

        lib.parakeet_free.argtypes = [ctypes.c_void_p]
        lib.parakeet_free.restype = None

        # Optional: per-token times, used to notice speech the decoder skipped.
        try:
            lib.parakeet_full_n_tokens.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.parakeet_full_n_tokens.restype = ctypes.c_int
            lib.parakeet_full_get_token_data.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.parakeet_full_get_token_data.restype = _ParakeetTokenData
            self._can_time = True
        except AttributeError:
            self._can_time = False
        try:
            lib.parakeet_version.argtypes = []
            lib.parakeet_version.restype = ctypes.c_char_p
            self.version = (lib.parakeet_version() or b"").decode("utf-8", "replace")
        except AttributeError:
            self.version = ""

        cparams = lib.parakeet_context_default_params()
        cparams.use_gpu = self.use_gpu
        cparams.gpu_device = 0

        t0 = time.monotonic()
        ctx = lib.parakeet_init_from_file_with_params(str(self.model_path).encode("utf-8"), cparams)
        if not ctx:
            self.log(f"parakeet: failed to load {self.model_path.name}")
            return False

        self._lib = lib
        self._ctx = ctx
        # Warm up Metal shaders so the first real dictation is already instant.
        try:
            self.transcribe(np.zeros(8000, dtype=np.float32))
        except Exception:  # noqa: BLE001
            pass
        version = f" (whisper.cpp {self.version})" if self.version else ""
        self.log(f"parakeet: {self.model_path.name} loaded on GPU in {time.monotonic() - t0:.2f}s{version}")
        if self._can_time:
            self._has_times = self._times_work()
        return True

    def _check_times_later(self) -> None:
        """The test phrase could not be made just now (right after login, say): try once more."""
        def again() -> None:
            end = time.monotonic() + 60
            while self.mic_free is not None and not self.mic_free() and time.monotonic() < end:
                time.sleep(0.2)
            if self._ctx:
                self._has_times = self._times_work(retry=False)
                self.log(f"parakeet: word-time check, second try: {'ok' if self._has_times else 'still failing'}")
        self._timer = threading.Timer(120, again)
        self._timer.daemon = True
        self._timer.start()

    def _times_work(self, retry: bool = True) -> bool:
        """Decode a spoken test phrase and check that the word times make sense on this Mac's
        library. It runs before Whisper says it is ready, so if a wrong library version crashes
        here, the updater sees a failed start and goes back to the previous version. Whatever
        cannot be checked stays off."""
        problem = "say could not make the test phrase"
        try:
            made = False
            for voice in ([], ["-v", "Samantha"], ["-v", "Daniel"]):  # the Mac's own voice first
                # Never start a program while a microphone is open or closing: that holds up the
                # sound thread, and has stalled a closing microphone for 5 s. The check waits.
                if self.mic_free is not None and not self.mic_free():
                    raise RuntimeError("someone is dictating; it is done a little later")
                speech = self._test_phrase(voice)
                if speech is None:
                    continue
                made = True
                quiet = np.random.default_rng(0).normal(0.0, 0.0005, 8000).astype(np.float32)  # 0.5 s
                text, spans = self.transcribe_timed(np.concatenate((quiet, speech, quiet)), unchecked=True)
                end = 0.5 + speech.size / 16000.0
                # Right units: the words lie inside the audio and reach to where the speech ends. (The
                # first one may come out a few tenths early: this model does not align more exactly.)
                if spans and spans[0][0] <= 1.2 and 0.5 * end <= spans[-1][1] <= end + 0.5:
                    return True
                problem = f"got {spans[:1]}..{spans[-1:]} in {end:.1f}s of test speech" if spans else f"no word times (heard {text!r})"
            if not made:
                raise RuntimeError(problem)
        except Exception as exc:  # noqa: BLE001
            problem = str(exc)
            if retry:
                self._check_times_later()
        self.log(f"parakeet: word-time check failed ({problem}); the skipped-speech check is off")
        return False

    @staticmethod
    def _test_phrase(voice: list[str]) -> np.ndarray | None:
        """A short spoken phrase from the Mac's own speech voice, as 16 kHz samples. None when
        this voice cannot make it (it hangs, fails, or writes something unreadable)."""
        try:
            with tempfile.TemporaryDirectory(prefix="whisper-") as tmp:
                wav = Path(tmp) / "check.wav"
                done = subprocess.run(
                    ["say", *voice, "-o", str(wav), "--file-format=WAVE", "--data-format=LEI16@16000",
                     "one two three four five"], capture_output=True, timeout=4,
                )
                if done.returncode != 0 or not wav.exists():
                    return None
                with wave.open(str(wav), "rb") as fh:
                    if fh.getframerate() != 16000 or fh.getsampwidth() != 2:
                        return None
                    speech = np.frombuffer(fh.readframes(fh.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    if fh.getnchannels() > 1:
                        speech = speech.reshape(-1, fh.getnchannels()).mean(axis=1)
        except (subprocess.SubprocessError, wave.Error, EOFError, OSError, ValueError):
            return None
        return speech if speech.size >= 8000 else None  # half a second or more: a real phrase

    def transcribe(self, samples: np.ndarray) -> str:
        """Transcribe 16 kHz mono float32 audio directly from memory."""
        return self.transcribe_timed(samples)[0]

    def transcribe_timed(self, samples: np.ndarray, unchecked: bool = False) -> tuple[str, list[tuple[float, float]] | None]:
        """Like transcribe(), plus the (start, end) time in seconds of every token it produced.
        The times are None when this library cannot provide them (or they look wrong).
        unchecked: read the times even though they have not passed the startup check (the check itself)."""
        audio = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if audio.size == 0:
            return "", []
        # Pad tiny clips to >= 0.4 s with silence so mel spectrogram never underflows.
        if audio.size < 6400:
            audio = np.pad(audio, (0, 6400 - audio.size))
        with self._lock:
            if not self._ctx or self._lib is None:  # checked under the lock: stop() frees it under the lock
                raise RuntimeError("parakeet engine is not loaded")
            params = self._lib.parakeet_full_default_params(0)  # PARAKEET_SAMPLING_GREEDY
            params.n_threads = self.threads
            params.no_context = True
            ptr = audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = self._lib.parakeet_full(self._ctx, params, ptr, int(audio.size))
            if rc != 0:
                raise RuntimeError(f"parakeet_full returned {rc}")
            n = self._lib.parakeet_full_n_segments(self._ctx)
            parts = []
            spans: list[tuple[float, float]] | None = [] if self._has_times or unchecked else None
            for i in range(n):
                raw = self._lib.parakeet_full_get_segment_text(self._ctx, i)
                if raw:
                    part = raw.decode("utf-8", "replace").strip()
                    if part:
                        parts.append(part)
                if spans is not None:
                    for j in range(self._lib.parakeet_full_n_tokens(self._ctx, i)):
                        data = self._lib.parakeet_full_get_token_data(self._ctx, i, j)
                        spans.append((data.t0 / 100.0, data.t1 / 100.0))
            if spans is not None:
                # Times must lie inside the audio and never run backwards; otherwise don't trust them.
                limit = audio.size / 16000.0 + 2.0
                sane = all(0.0 <= a <= b <= limit for a, b in spans) and all(
                    x[0] <= y[0] for x, y in zip(spans, spans[1:])
                )
                if not sane:
                    if not self._warned_times:
                        self._warned_times = True
                        self.log("parakeet: word times out of range; ignoring them")
                    spans = None
            return " ".join(parts).strip(), spans

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        with self._lock:
            if self._ctx and self._lib is not None:
                try:
                    self._lib.parakeet_free(self._ctx)
                except Exception:  # noqa: BLE001
                    pass
            self._ctx = None

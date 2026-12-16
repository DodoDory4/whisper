"""Local NVIDIA Parakeet TDT 0.6B v3 via whisper.cpp's libparakeet.dylib (Metal GPU).

Zero network, zero WAV I/O, zero subprocess overhead: audio numpy float32 buffers
go straight from RAM into the loaded Metal context (~0.10-0.25 s per take on M4).
"""
from __future__ import annotations

import ctypes
import shutil
import threading
import time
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
        self.log(f"parakeet: {self.model_path.name} loaded on GPU in {time.monotonic() - t0:.2f}s")
        return True

    def transcribe(self, samples: np.ndarray) -> str:
        """Transcribe 16 kHz mono float32 audio directly from memory."""
        if not self._ctx or self._lib is None:
            raise RuntimeError("parakeet engine is not loaded")
        audio = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if audio.size == 0:
            return ""
        # Pad tiny clips to >= 0.4 s with silence so mel spectrogram never underflows.
        if audio.size < 6400:
            audio = np.pad(audio, (0, 6400 - audio.size))
        with self._lock:
            params = self._lib.parakeet_full_default_params(0)  # PARAKEET_SAMPLING_GREEDY
            params.n_threads = self.threads
            params.no_context = True
            ptr = audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = self._lib.parakeet_full(self._ctx, params, ptr, int(audio.size))
            if rc != 0:
                raise RuntimeError(f"parakeet_full returned {rc}")
            n = self._lib.parakeet_full_n_segments(self._ctx)
            parts = []
            for i in range(n):
                raw = self._lib.parakeet_full_get_segment_text(self._ctx, i)
                if raw:
                    part = raw.decode("utf-8", "replace").strip()
                    if part:
                        parts.append(part)
            return " ".join(parts).strip()

    def stop(self) -> None:
        with self._lock:
            if self._ctx and self._lib is not None:
                try:
                    self._lib.parakeet_free(self._ctx)
                except Exception:  # noqa: BLE001
                    pass
            self._ctx = None

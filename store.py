"""What Whisper keeps on this Mac, outside the code folder so updates never touch it.

History: the last dictations, so that none is ever lost (copy or paste again from the menu bar).
Stats:   numbers about how Whisper performs. Never a word of what was said.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

DATA_DIR = Path.home() / "Library" / "Application Support" / "Whisper"


def _write_private(path: Path, text: str) -> None:
    """Write a file only its owner can read, replacing the old one in a single step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def clean(text: str) -> str:
    """Text without half characters (a cloud answer cut in the middle of an emoji has one): they
    can be neither saved nor typed."""
    return text.encode("utf-8", "ignore").decode("utf-8")


class History:
    """The last `keep` dictations, newest first, at most `days` old."""

    def __init__(self, path: Path | None = None, keep: int = 50, days: float = 7.0):
        self.path = path or DATA_DIR / "history.json"
        self.keep, self.days = keep, days
        self.enabled = True
        self._lock = threading.Lock()
        self._items: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._items is None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._items = [i for i in data if isinstance(i, dict) and isinstance(i.get("text"), str)]
            except (OSError, ValueError):
                self._items = []
        return self._items

    def _prune(self, items: list[dict], now: float) -> list[dict]:
        oldest = now - self.days * 86400
        return [i for i in items if float(i.get("at", 0)) >= oldest][: self.keep]

    def _save(self) -> None:
        try:
            _write_private(self.path, json.dumps(self._items, ensure_ascii=False))
        except (OSError, ValueError):
            pass  # a full disk must not cost a dictation: it stays in memory

    def add(self, text: str, app: str = "", language: str = "", when: float | None = None,
            force: bool = False) -> dict | None:
        """force: keep it even while the history is switched off (a recovered take has nowhere else to go)."""
        text = clean(text).strip()
        if not text or not (self.enabled or force):
            return None
        now = time.time() if when is None else when
        item = {"id": f"{int(now * 1000)}", "at": now, "text": text, "app": app,
                "language": language, "words": len(text.split())}
        with self._lock:
            items = self._load()
            if items and items[0]["id"] == item["id"]:
                item["id"] += "b"
            self._items = self._prune([item] + items, now)
            self._save()
        return item

    def items(self) -> list[dict]:
        with self._lock:
            items = self._load()
            kept = self._prune(items, time.time())
            if len(kept) != len(items):
                self._items = kept
                self._save()
            return list(kept)

    def get(self, item_id: str) -> dict | None:
        return next((i for i in self.items() if i["id"] == item_id), None)

    def update(self, item_id: str, text: str) -> None:
        """A better version of a dictation arrived after it was typed (a slow grammar fix)."""
        text = clean(text).strip()
        with self._lock:
            for item in self._load():
                if item["id"] == item_id and text and item["text"] != text:
                    item["text"], item["words"], item["improved"] = text, len(text.split()), True
                    self._save()
                    return

    def clear(self) -> None:
        with self._lock:
            self._items = []
            self._save()


class Pending:
    """The sound of takes that are still being worked on. Written the moment the key is let go and
    removed when the text is in the history, so a crash, a restart or an update in between cannot
    lose what was said: the next start finishes them."""

    def __init__(self, folder: Path | None = None, keep: int = 5, days: float = 7.0):
        self.folder = folder or DATA_DIR / "pending"
        self.keep, self.days = keep, days

    def save(self, samples, language: str = "auto"):
        """samples: float32 numpy array at 16 kHz. Returns the file, or None when it could not be written."""
        import numpy as np
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            os.chmod(self.folder, 0o700)
            lang = language if language.isalnum() else "auto"
            path = self.folder / f"{int(time.time() * 1000)}-{lang}.npy"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                np.save(f, (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16))
            return path
        except Exception:  # noqa: BLE001 - never let this cost the take itself
            return None

    def done(self, path) -> None:
        if path is not None:
            try:
                Path(path).unlink()
            except OSError:
                pass

    def clear(self, keep=()) -> None:
        """Forget every take kept here, except the ones in `keep` (being worked on right now)."""
        try:
            files = list(self.folder.glob("*.npy"))
        except OSError:
            return
        keep = {Path(p) for p in keep if p is not None}
        for f in files:
            if f not in keep:
                try:
                    f.unlink()
                except OSError:
                    pass

    def leftovers(self) -> list[Path]:
        """Takes an earlier run did not finish, oldest first. Thrown away here: a take that was
        being tried when Whisper last died (it may be what killed it), takes over `days` old, and
        all but the newest `keep`. Call this before the first take of a run is saved."""
        try:
            files = sorted(self.folder.glob("*.npy"))
        except OSError:
            return []
        oldest = time.time() - self.days * 86400
        fresh = [f for f in files if not f.stem.endswith("-retry")]
        out = []
        for f in files:
            try:
                if f.stem.endswith("-retry") or f.stat().st_mtime < oldest or f in fresh[: -self.keep]:
                    f.unlink()
                else:
                    out.append(f)
            except OSError:
                pass
        return out

    def load(self, path) -> tuple[Path, object, str]:
        """Mark one leftover as being tried, then read it: (its name now, samples, language).
        Should Whisper die on it, the next start throws it away; the others are not touched
        until it is their turn."""
        import numpy as np
        path = Path(path)
        trying = path.with_name(path.stem + "-retry.npy")
        path.rename(trying)
        return trying, np.load(trying).astype(np.float32) / 32767.0, path.stem.split("-")[-1]

    def later(self, path) -> None:
        """Trying it failed without killing Whisper (no speech engine worked just now): keep it
        for the next start."""
        path = Path(path)
        if path.stem.endswith("-retry"):
            try:
                path.rename(path.with_name(path.stem[: -len("-retry")] + ".npy"))
            except OSError:
                pass


class Stats:
    """One line of numbers per take. Refuses anything that could be dictated text."""

    def __init__(self, path: Path | None = None, keep: int = 5000):
        self.path = path or DATA_DIR / "stats.jsonl"
        self.keep = keep
        self._lock = threading.Lock()
        self._lines = None

    @staticmethod
    def _safe(value) -> bool:
        if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
            return True
        # short labels only ("typed", "nl", "parakeet", "08c6a1a"): no spaces, so never a sentence
        return isinstance(value, str) and len(value) <= 24 and not any(c.isspace() for c in value)

    def add(self, **numbers) -> dict:
        row = {"at": round(time.time(), 2)}
        row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in numbers.items() if self._safe(v)})
        line = json.dumps(row, separators=(",", ":"))
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self._lines = (self._lines if self._lines is not None else self._count()) + 1
                if self._lines > self.keep * 1.2:
                    rows = self.path.read_text(encoding="utf-8").splitlines()[-self.keep:]
                    _write_private(self.path, "\n".join(rows) + "\n")
                    self._lines = len(rows)
            except OSError:
                pass
        return row

    def _count(self) -> int:
        try:
            with open(self.path, "rb") as f:
                return sum(1 for _ in f) - 1  # the line just written is counted by the caller
        except OSError:
            return 0

    def rows(self, last: int | None = None, **where) -> list[dict]:
        """Rows oldest first; `where` keeps the rows whose fields equal the given values."""
        out = []
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if all(row.get(k) == v for k, v in where.items()):
                        out.append(row)
        except OSError:
            return []
        return out[-last:] if last else out


def change_kind(before: str, after: str) -> str:
    """How much a step changed a text, as a label (for Stats): same | marks | removed | rewrite."""
    import re
    if before == after:
        return "same"
    a = re.sub(r"[^\w\s]", "", before.lower()).split()
    b = re.sub(r"[^\w\s]", "", after.lower()).split()
    if a == b:
        return "marks"  # only punctuation or capitals
    it = iter(a)
    if all(word in it for word in b):
        return "removed"  # only words taken out (fillers, stutters)
    return "rewrite"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]

"""Manifest-based idempotency and resume.

Every expensive stage records an entry in a JSON manifest:
    key -> {status, path, sha256, bytes, produced_by, ts, meta}
Before running, a stage calls `manifest.is_done(key)`; if the recorded artifact still
exists and (optionally) its checksum validates, the stage is skipped. The manifest lives
locally under scratch AND is mirrored to Drive, so a fresh node can resume from Drive.

Writes are atomic (temp file + os.replace) so a crash never corrupts the manifest.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .logging_utils import get_logger

log = get_logger("state")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Manifest:
    def __init__(self, path: str | Path, multiprocess: bool | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {}
        # Re-entrant lock makes the manifest thread-safe: the read-modify-write-save in mark_done/
        # mark_failed (and the json.dump over the shared dict in _save) must not interleave across
        # the parallel-download worker threads.
        self._lock = threading.RLock()
        # Cross-PROCESS safety (opt-in): when several jobs write the SAME manifest concurrently (e.g. the
        # 4-GPU P7 fan-out, one site-group per GPU), each mark_* must flock + RELOAD-from-disk + mutate +
        # save, else processes clobber each other's entries (last-writer-wins). Default off so the normal
        # single-job pipeline keeps the fast in-process path. Enable via arg or MANGROVE_MANIFEST_MP=1.
        self._mp = multiprocess if multiprocess is not None else os.environ.get("MANGROVE_MANIFEST_MP") == "1"
        self._lockfd = None
        if self._mp:
            self._lockfd = open(self.path.with_suffix(self.path.suffix + ".lock"), "w")
        self._load()

    def _locked_write(self, mutate) -> None:
        """Apply mutate(self._data) then persist. Cross-process safe when multiprocess=True (flock +
        reload-from-disk so concurrent writers don't lose each other's entries)."""
        with self._lock:
            if self._lockfd is None:
                mutate(self._data); self._save(); return
            fcntl.flock(self._lockfd, fcntl.LOCK_EX)
            try:
                self._load()                 # pick up other processes' writes before mutating
                mutate(self._data)
                self._save()
            finally:
                fcntl.flock(self._lockfd, fcntl.LOCK_UN)

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError) as e:
                # Corrupt manifest must not silently wipe progress.
                bak = self.path.with_suffix(".corrupt.bak")
                try:
                    self.path.replace(bak)
                    log.error("Manifest corrupt (%s); moved to %s. Starting empty.", e, bak)
                except OSError:
                    log.error("Manifest corrupt and un-renamable (%s). Starting empty.", e)
                self._data = {}

    def _save(self) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self._data, f, indent=2, sort_keys=True)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    # ---- API (all manifest access is lock-guarded -> thread-safe) ----
    def is_done(self, key: str, verify_checksum: bool = False) -> bool:
        with self._lock:
            e = self._data.get(key)
            if not e or e.get("status") != "done":
                return False
            p = e.get("path")
            if p is not None:
                fp = Path(p)
                if not fp.exists():
                    log.info("manifest: '%s' recorded done but file missing -> redo", key)
                    return False
                # validate-on-resume: a recorded byte-size that no longer matches means the file was
                # truncated by a crashed/partial write -> redo instead of trusting a corrupt artifact.
                if e.get("bytes") is not None and fp.is_file() and fp.stat().st_size != e["bytes"]:
                    log.warning("manifest: '%s' size %d != recorded %d -> redo (truncated?)",
                                key, fp.stat().st_size, e["bytes"])
                    return False
                if verify_checksum and e.get("sha256"):
                    if sha256_file(p) != e["sha256"]:
                        log.warning("manifest: '%s' checksum mismatch -> redo", key)
                        return False
            return True

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._data.get(key)

    def mark_done(self, key: str, path: str | Path | None = None,
                  produced_by: str = "", checksum: bool = True,
                  meta: dict | None = None) -> None:
        entry: dict[str, Any] = {
            "status": "done",
            "produced_by": produced_by,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "meta": meta or {},
        }
        if path is not None:
            p = Path(path)
            entry["path"] = str(p)
            if p.exists() and p.is_file():
                entry["bytes"] = p.stat().st_size
                if checksum:
                    entry["sha256"] = sha256_file(p)   # outside lock would be nicer, but cheap+safe
        self._locked_write(lambda d: d.__setitem__(key, entry))
        log.info("manifest: marked DONE '%s'%s", key, f" -> {path}" if path else "")

    def mark_failed(self, key: str, error: str) -> None:
        self._locked_write(lambda d: d.__setitem__(key, {
            "status": "failed", "error": error,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }))

    def all(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def summary(self) -> str:
        with self._lock:
            done = sum(1 for e in self._data.values() if e.get("status") == "done")
            failed = sum(1 for e in self._data.values() if e.get("status") == "failed")
            return f"{done} done, {failed} failed, {len(self._data)} total"


class RunLock:
    """Exclusive cross-process lock (flock) so only ONE pipeline job runs at a time. The manifest is
    not concurrency-safe (atomic save, but no per-write lock), so two simultaneous jobs would clobber
    each other's progress. Acquired around a run; refuses to start (clear error) if another holds it.
    Use as a context manager: ``with RunLock(path): run(...)``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fd = None

    def __enter__(self) -> "RunLock":
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = open(self.path, "w")
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self._fd.close()
            self._fd = None
            raise RuntimeError(
                f"another pipeline run holds the lock {self.path}; refusing to start a second job "
                "(the manifest is not concurrency-safe). Wait for it, or scancel it first."
            ) from e
        self._fd.write(str(os.getpid()))
        self._fd.flush()
        log.info("acquired run-lock %s (pid %d)", self.path, os.getpid())
        return self

    def __exit__(self, *exc) -> None:
        import fcntl
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            self._fd.close()
            self._fd = None

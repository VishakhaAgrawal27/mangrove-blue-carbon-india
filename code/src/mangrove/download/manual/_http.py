"""HTTP download helper: streaming, resumable, retried, validated."""
from __future__ import annotations

import time
from pathlib import Path

import requests

from ...errors import DownloadError
from ...logging_utils import get_logger

log = get_logger("dl.http")


def download_file(url: str, dest: str | Path, *, retries: int = 4, timeout: int = 120,
                  expect_min_bytes: int = 1, resume: bool = True,
                  headers: dict | None = None) -> Path:
    """Stream `url` -> `dest` with retry + resume (HTTP Range). Idempotent: if dest exists
    and is >= expect_min_bytes, returns immediately."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= expect_min_bytes:
        log.info("exists, skip download: %s (%d bytes)", dest, dest.stat().st_size)
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        pos = part.stat().st_size if (resume and part.exists()) else 0
        hdr = dict(headers or {})
        mode = "wb"
        if pos:
            hdr["Range"] = f"bytes={pos}-"
            mode = "ab"
        try:
            with requests.get(url, stream=True, timeout=timeout, headers=hdr) as r:
                if pos and r.status_code == 200:  # server ignored Range -> restart
                    pos, mode = 0, "wb"
                elif r.status_code not in (200, 206):
                    raise DownloadError(f"HTTP {r.status_code} for {url}")
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
            if part.stat().st_size < expect_min_bytes:
                raise DownloadError(
                    f"downloaded {part.stat().st_size} < expected {expect_min_bytes} bytes")
            part.replace(dest)
            log.info("downloaded %s (%d bytes)", dest, dest.stat().st_size)
            return dest
        except (requests.RequestException, DownloadError) as e:
            last_err = e
            log.warning("download attempt %d/%d failed: %s", attempt, retries, e)
            time.sleep(min(60, 5 * attempt))
    raise DownloadError(f"failed to download {url} after {retries} attempts",
                        hint=str(last_err))


def download_many(tasks, manifest, drive, *, subdir: str, expect_min_bytes: int,
                  produced_by: str = "dl", workers: int = 8, timeout: int = 60,
                  retries: int = 2) -> list:
    """Download many files CONCURRENTLY (per-connection-throttled servers scale ~linearly with
    parallel streams), then push each to Drive. Concurrency-safety design:

      * Each task writes a DISTINCT dest (+ its own .part) -> no file collisions.
      * Download + rclone push run in worker THREADS (the slow, I/O-bound part). rclone push is a
        separate subprocess per file to a distinct remote path -> process-safe.
      * The manifest is mutated ONLY in the main thread, as each future completes (single-writer);
        Manifest is also internally lock-guarded as defense-in-depth.

    tasks: iterable of (key, urls, dest) where `urls` is a failover list (try in order until one
    works). Returns the list of successfully-downloaded local paths.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    tasks = list(tasks)
    out: list = []
    if not tasks:
        return out

    def _work(task):
        key, urls, dest = task
        last = None
        for u in urls:
            try:
                download_file(u, dest, expect_min_bytes=expect_min_bytes, timeout=timeout,
                              retries=retries)
                push_manual(drive, [dest], subdir=subdir)     # durable on Drive (parallel rclone)
                return key, dest, True, u, None
            except DownloadError as e:
                last = e
        return key, dest, False, None, last

    n = min(workers, len(tasks))
    log.info("parallel download: %d files, %d workers -> %s", len(tasks), n, subdir or "(root)")
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(_work, t) for t in tasks]
        for f in as_completed(futs):
            key, dest, ok, url, err = f.result()      # mark_done/failed only here (main thread)
            if ok:
                manifest.mark_done(key, path=dest, produced_by=produced_by, meta={"url": url})
                out.append(dest)
            else:
                manifest.mark_failed(key, str(err))
                log.warning("download failed %s: %s", key, err)
    return out


def drive_for(cfg, drive=None):
    """Return the given Drive, or construct one from cfg. Lets every P3 manual source push its
    outputs to the durable store (data-residency: Drive is the single source of truth)."""
    if drive is not None:
        return drive
    from ...drive import Drive
    return Drive(cfg.drive_remote, cfg.drive_root)


def push_manual(drive, files, subdir: str = "") -> list[str]:
    """Push manual-download outputs to Drive (checksum + size-verified by Drive.push) under an
    optional subdir (flat at root if none). Returns the remote-relative paths actually pushed.
    Per-file isolation: a failed push is logged and skipped (local copy remains; reconciled next run)."""
    pushed: list[str] = []
    for f in files:
        f = Path(f)
        rel = f"{subdir}/{f.name}" if subdir else f.name
        try:
            drive.push(f, rel)
            pushed.append(rel)
        except Exception as e:  # noqa: BLE001
            log.warning("manual push to Drive failed for %s: %s", rel, e)
    return pushed

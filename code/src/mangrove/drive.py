"""Google Drive durable store via rclone.

Drive (remote `gdrive:`, folder `mangrove-project/`) is the source of truth because Ada
/scratch is node-local and purged ~7 days. All push/pull go through rclone with retries.
Every method fails loudly with the rclone stderr so network issues are diagnosable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from .errors import DriveError
from .logging_utils import get_logger

log = get_logger("drive")


class Drive:
    def __init__(self, remote: str = "gdrive:", root: str = "mangrove-project",
                 retries: int = 3, retry_wait: float = 5.0, root_folder_id: str | None = None):
        self.remote = remote.rstrip(":") + ":"
        # Resolving the project folder by ID (not by name each call) eliminates the intermittent
        # "directory not found" failures on the gdrive: root. With a folder-ID root, gdrive: points
        # AT the project folder, so remote paths are relative to it (no 'mangrove-project/' prefix).
        self.root_folder_id = root_folder_id or os.environ.get("MANGROVE_DRIVE_FOLDER_ID") or None
        self.root = "" if self.root_folder_id else root.strip("/")
        self.retries = retries
        self.retry_wait = retry_wait
        # Reliability flags applied to EVERY rclone call: retry transient API/network errors and pace
        # requests so bursts don't trip Drive rate-limits (the cause of the intermittent skips).
        # Modest retries: the folder-ID root (below) is the real reliability fix, so heavy rclone
        # operation retries are unnecessary AND harmful — they made a GENUINELY-ABSENT single file
        # (e.g. the merged stack that only exists as GEE shards) retry for ~20 min before the
        # reassembly fallback could trigger. Keep low-level (transient HTTP 5xx) retries only.
        # --tpslimit caps API queries/sec to stay UNDER Drive's "Queries per minute" quota (parallel
        # shard downloads + folder listings were tripping 403s -> failed listings -> silently-skipped
        # years). Modest operation retries (with the drive.py backoff loop) absorb the transient 403s.
        self._gflags = ["--low-level-retries", "10", "--retries", "2", "--tpslimit", "6",
                        "--drive-pacer-min-sleep", "200ms", "--timeout", "120s", "--contimeout", "30s"]
        if self.root_folder_id:
            self._gflags += ["--drive-root-folder-id", self.root_folder_id]
        if shutil.which("rclone") is None:
            raise DriveError("rclone not found on PATH",
                             hint="install rclone and configure the 'gdrive:' remote")

    # ---- remote path helpers ----
    def rpath(self, *parts: str) -> str:
        sub = "/".join(p.strip("/") for p in parts if p)
        if not self.root:                       # folder-ID root: paths are relative to the folder
            return f"{self.remote}{sub}"
        return f"{self.remote}{self.root}" + (f"/{sub}" if sub else "")

    def _run(self, args: list[str], check: bool = True,
             timeout: int = 3600) -> subprocess.CompletedProcess:
        last = None
        for attempt in range(1, self.retries + 1):
            try:
                cp = subprocess.run(["rclone", *args, *self._gflags], capture_output=True,
                                    text=True, timeout=timeout)
                if cp.returncode == 0 or not check:
                    return cp
                last = cp
                log.warning("rclone %s failed (attempt %d/%d): %s",
                            args[0], attempt, self.retries, cp.stderr.strip()[:300])
                # NOTE: do NOT fail-fast on "directory not found" — a RATE-LIMITED listing also reports
                # that, and breaking here was causing transient 403s to skip data. Reassemble-first
                # (which lists shards, not the slow single-file probe) already avoids slow genuine
                # not-founds, so retrying here is safe + necessary for rate-limit resilience.
            except subprocess.TimeoutExpired as e:
                last = e
                log.warning("rclone %s timed out (attempt %d/%d)", args[0], attempt, self.retries)
            if attempt < self.retries:
                time.sleep(self.retry_wait * attempt)
        stderr = getattr(last, "stderr", "") or str(last)
        raise DriveError(f"rclone {' '.join(args)} failed after {self.retries} attempts",
                         hint=stderr.strip()[:500])

    # ---- operations ----
    def ensure_root(self, subdirs: list[str] | None = None) -> None:
        self._run(["mkdir", self.rpath()])
        for d in subdirs or []:
            self._run(["mkdir", self.rpath(d)])
        log.info("Drive root ready: %s", self.rpath())

    def exists(self, remote_rel: str) -> bool:
        cp = self._run(["lsf", self.rpath(remote_rel)], check=False, timeout=300)
        return cp.returncode == 0 and bool(cp.stdout.strip())

    def push(self, local: str | Path, remote_rel: str, verify: bool = True) -> None:
        """Copy a local file/dir to Drive (idempotent; rclone skips unchanged), checksum-verified.
        For a single file, after the copy the remote byte-size is re-read and compared to the local
        size (verify=True) so a partial/failed upload can never be silently trusted by mark_done."""
        local = Path(local)
        if not local.exists():
            raise DriveError(f"push source missing: {local}")
        dest = self.rpath(remote_rel)
        if local.is_dir():
            self._run(["copy", str(local), dest, "--transfers", "4", "--checkers", "8", "--checksum"])
        else:
            self._run(["copyto", str(local), dest, "--checksum"])
            if verify:
                rb = self.size(remote_rel)
                lb = local.stat().st_size
                if rb != lb:
                    raise DriveError(
                        f"push verify failed for {remote_rel}: local {lb} B != remote {rb} B",
                        hint="upload was partial/failed; re-run (idempotent) — do NOT mark_done")
        log.info("pushed %s -> %s", local, dest)

    def size(self, remote_rel: str = "") -> int | None:
        """Total bytes of a remote file/dir, or None if it does not exist. Feeds verify() and the
        disk guard (require_free before a pull)."""
        import json
        cp = self._run(["size", self.rpath(remote_rel), "--json"], check=False, timeout=300)
        if cp.returncode != 0:
            return None
        try:
            return int(json.loads(cp.stdout)["bytes"])
        except (ValueError, KeyError, TypeError):
            return None

    def verify(self, local: str | Path, remote_rel: str) -> bool:
        """True iff the remote object exists and its byte-size matches the local file."""
        local = Path(local)
        if not local.exists():
            return False
        rb = self.size(remote_rel)
        return rb is not None and rb == local.stat().st_size

    def pull(self, remote_rel: str, local: str | Path) -> Path:
        """Copy a Drive file/dir to local. Returns local path."""
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        src = self.rpath(remote_rel)
        # decide file vs dir by probing
        cp = self._run(["lsf", src, "--dirs-only"], check=False, timeout=300)
        is_dir = cp.returncode == 0 and bool(cp.stdout.strip())
        if is_dir:
            self._run(["copy", src, str(local), "--transfers", "4", "--checkers", "8"])
        else:
            self._run(["copyto", src, str(local)])
        log.info("pulled %s -> %s", src, local)
        return local

    def list(self, remote_rel: str = "") -> list[str]:
        # check=True so a rate-limited/transient listing is RETRIED (with backoff) rather than silently
        # returning empty — an empty result was being mistaken for "no shards" and SKIPPING a year.
        try:
            cp = self._run(["lsf", self.rpath(remote_rel)], check=True, timeout=300)
        except DriveError:
            return []
        return [x for x in cp.stdout.splitlines() if x.strip()]

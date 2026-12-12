"""Earth Engine export-task management with resume.

Heavy rasters are exported server-side to Google Drive (no size cap). Tasks are keyed by a
deterministic description; on rerun we reattach to an existing RUNNING/COMPLETED task
instead of re-exporting. Small tabular/array results are pulled directly via getInfo /
computePixels with retry. Every failure surfaces the EE error message.
"""
from __future__ import annotations

import os
import time

from ..errors import GEETaskError
from ..logging_utils import get_logger

log = get_logger("gee_export")


def _force_reexport() -> bool:
    """When MANGROVE_FORCE_REEXPORT is set, do NOT honor a stale SUCCEEDED EE task as 'done'
    (still reattach to RUNNING/PENDING to avoid duplicate concurrent exports). Needed for a
    one-time clean re-export after a code change (e.g. Float32 cast + operational-AOI mask):
    EE keeps task history forever, so descriptions that succeeded under the OLD code would
    otherwise be skipped, silently keeping outdated outputs. The manifest still gates already
    -recorded exports, so leaving this on only forces re-export of items not yet marked done."""
    return os.environ.get("MANGROVE_FORCE_REEXPORT", "").strip().lower() in ("1", "true", "yes")

# Earth Engine task descriptions must match ^[A-Za-z0-9_-]{1,100}$
def safe_desc(name: str) -> str:
    out = "".join(c if (c.isalnum() or c in "_-") else "_" for c in name)
    return out[:100] or "task"


def find_task(ee, description: str):
    """Return the most-recent ee task dict with this description in a live/finished state, else None.

    listOperations() returns newest-first, so the first match is the latest attempt — important
    when a description has been exported more than once (e.g. after a deleted/empty output).
    """
    try:
        for t in ee.data.listOperations():
            md = t.get("metadata", {})
            if md.get("description") == description:
                state = md.get("state")
                if state in ("PENDING", "RUNNING", "SUCCEEDED", "COMPLETED"):
                    return t
    except Exception as e:  # noqa: BLE001
        log.warning("listOperations failed (continuing as if no task): %s", e)
    return None


class _DescTask:
    """Adapter giving a `.status()` interface for a task we did NOT start (reattach case),
    by looking it up by description. Lets _poll_handle treat both cases uniformly."""
    def __init__(self, ee, desc):
        self._ee, self._desc = ee, desc

    def status(self):
        md = (find_task(self._ee, self._desc) or {}).get("metadata", {})
        return {"state": md.get("state", "UNKNOWN"),
                "error_message": str(md.get("error", ""))}


def _poll_handle(task, desc, ee, poll_seconds, timeout_hours, kind="export"):
    """Poll a task we started, by its own handle (avoids matching a stale same-name op)."""
    deadline = time.time() + timeout_hours * 3600
    while time.time() < deadline:
        try:
            state = task.status().get("state", "UNKNOWN")
        except Exception:  # noqa: BLE001 — fall back to description lookup on transient API errors
            state = (find_task(ee, desc) or {}).get("metadata", {}).get("state", "UNKNOWN")
        if state in ("SUCCEEDED", "COMPLETED"):
            log.info("%s '%s' COMPLETED", kind, desc)
            return "COMPLETED"
        if state in ("FAILED", "CANCELLED"):
            try:
                err = task.status().get("error_message", "")
            except Exception:  # noqa: BLE001
                err = ""
            raise GEETaskError(f"{kind} '{desc}' {state}: {err}",
                               hint="inspect at https://code.earthengine.google.com/tasks")
        log.info("%s '%s' state=%s; waiting %ds", kind, desc, state, poll_seconds)
        time.sleep(poll_seconds)
    raise GEETaskError(f"{kind} '{desc}' timed out after {timeout_hours}h",
                       hint="increase gee.task_timeout_hours or reduce the region")


def export_image_to_drive(ee, image, *, description: str, folder: str, region,
                          scale: int, crs: str = "EPSG:4326",
                          max_pixels: int = 1_000_000_000,
                          poll_seconds: int = 30, timeout_hours: float = 12.0,
                          reattach: bool = True, verify_remote=None):
    """Start (or reattach to) a Drive export and block until it finishes.

    Returns the final task state string. Raises GEETaskError on failure/timeout.
    The exported GeoTIFF(s) land in Drive folder `folder` named `description`.

    `verify_remote`: optional zero-arg callable returning True iff the expected output
    actually exists in Drive. EE keeps task history forever, so a SUCCEEDED op is honored
    as "done" ONLY when the artifact is really present; otherwise we re-export (handles
    deleted / empty / corrupt outputs instead of skipping forever).
    """
    desc = safe_desc(description)
    # GEE requires ALL bands of an exported image to share one data type, but composites
    # mix Float64 (e.g. bands touched by Python-float math / certain reducers) with Float32,
    # which fails with "Exported bands must have compatible data types". Cast the whole image
    # to Float32 here so every image export is uniform (safe for continuous rasters + masks).
    image = image.toFloat()
    existing = find_task(ee, desc) if reattach else None
    if existing:
        state = existing.get("metadata", {}).get("state")
        if state in ("SUCCEEDED", "COMPLETED"):
            if not _force_reexport() and (verify_remote is None or verify_remote()):
                log.info("export '%s' already completed on EE; skipping", desc)
                return "COMPLETED"
            log.warning("export '%s' SUCCEEDED on EE but %s — re-exporting", desc,
                        "forced re-export" if _force_reexport() else "output missing in Drive")
        else:
            log.info("reattaching to running export '%s' (state=%s)", desc, state)
            return _poll_handle(_DescTask(ee, desc), desc, ee, poll_seconds, timeout_hours)

    task = ee.batch.Export.image.toDrive(
        image=image, description=desc, folder=folder, fileNamePrefix=desc,
        region=region, scale=scale, crs=crs, maxPixels=max_pixels,
        fileFormat="GeoTIFF")
    try:
        task.start()
    except Exception as e:  # noqa: BLE001
        raise GEETaskError(f"could not start export '{desc}': {e}",
                           hint="check region size / scale / maxPixels and EE quota") from e
    log.info("started export '%s' -> Drive/%s (scale=%dm)", desc, folder, scale)
    return _poll_handle(task, desc, ee, poll_seconds, timeout_hours)


def run_image_exports(ee, manifest, jobs, *, folder: str, max_pixels: int,
                      poll_seconds: int = 30, timeout_hours: float = 12.0,
                      max_concurrent: int = 12, crs: str = "EPSG:4326"):
    """Concurrent, idempotent, resume-safe image-export engine (sliding window).

    `jobs`: list of dicts, each {key, desc, image, region, scale, produced_by, meta}. We keep up
    to `max_concurrent` Earth Engine batch tasks RUNNING at once (EE executes them in parallel
    server-side) and poll them together, marking the manifest done/failed per task as it finishes.
    This replaces the old one-export-at-a-time blocking loop — wall-clock drops ~`max_concurrent`x.

    Semantics preserved from `export_image_to_drive`: manifest-done jobs skip; image cast to
    Float32; RUNNING/PENDING tasks are reattached (no duplicate); SUCCEEDED tasks are honored
    UNLESS `MANGROVE_FORCE_REEXPORT` is set; each image is masked/clipped by the CALLER before
    being put in `jobs`. `max_concurrent<=1` reproduces the legacy sequential behaviour.
    Fail-soft: a failed/timed-out task is marked failed and does not stop the others.
    """
    from collections import deque
    todo = deque(j for j in jobs if not manifest.is_done(j["key"]))
    n_total = len(todo)
    if n_total:
        log.info("run_image_exports: %d job(s), up to %d concurrent", n_total, max_concurrent)
    active: dict[str, tuple] = {}            # desc -> (job, task_or_None)
    deadline = time.time() + timeout_hours * 3600
    n_done = n_fail = 0

    def _mark_done(job, desc):
        manifest.mark_done(job["key"], produced_by=job.get("produced_by", desc),
                           checksum=False, meta=job.get("meta", {}))

    def _start(job):
        desc = safe_desc(job["desc"])
        image = job["image"].toFloat()
        existing = find_task(ee, desc)
        if existing:
            st = existing.get("metadata", {}).get("state")
            if st in ("SUCCEEDED", "COMPLETED") and not _force_reexport():
                return desc, "DONE"
            if st in ("PENDING", "RUNNING"):
                log.info("reattaching to running export '%s'", desc)
                return desc, None               # reattach: poll by description
        task = ee.batch.Export.image.toDrive(
            image=image, description=desc, folder=folder, fileNamePrefix=desc,
            region=job["region"], scale=job["scale"], crs=job.get("crs", crs),
            maxPixels=max_pixels, fileFormat="GeoTIFF")
        task.start()
        log.info("started export '%s' (scale=%sm)", desc, job["scale"])
        return desc, task

    while todo or active:
        while todo and len(active) < max_concurrent:
            job = todo.popleft()
            try:
                desc, task = _start(job)
            except Exception as e:  # noqa: BLE001
                manifest.mark_failed(job["key"], str(e)); n_fail += 1
                log.error("start failed %s: %s (continuing)", job["key"], e); continue
            if task == "DONE":
                _mark_done(job, desc); n_done += 1; continue
            active[desc] = (job, task)
        if not active:
            continue
        time.sleep(poll_seconds)
        for desc, (job, task) in list(active.items()):
            try:
                state = (task.status().get("state", "UNKNOWN") if task is not None
                         else (find_task(ee, desc) or {}).get("metadata", {}).get("state", "UNKNOWN"))
            except Exception:  # noqa: BLE001
                state = (find_task(ee, desc) or {}).get("metadata", {}).get("state", "UNKNOWN")
            if state in ("SUCCEEDED", "COMPLETED"):
                _mark_done(job, desc); del active[desc]; n_done += 1
                log.info("export '%s' COMPLETED [%d/%d]", desc, n_done + n_fail, n_total)
            elif state in ("FAILED", "CANCELLED"):
                err = ""
                try:
                    err = task.status().get("error_message", "") if task is not None else ""
                except Exception:  # noqa: BLE001
                    pass
                manifest.mark_failed(job["key"], f"{state}: {err}"); del active[desc]; n_fail += 1
                log.error("export '%s' %s: %s (continuing)", desc, state, err)
            elif time.time() > deadline:
                manifest.mark_failed(job["key"], "poll timeout"); del active[desc]; n_fail += 1
                log.error("export '%s' timed out (continuing)", desc)
    if n_total:
        log.info("run_image_exports done: %d ok, %d failed", n_done, n_fail)


def export_table_to_drive(ee, fc, *, description: str, folder: str,
                          file_format: str = "CSV",
                          poll_seconds: int = 30, timeout_hours: float = 6.0,
                          reattach: bool = True, verify_remote=None):
    """Export a FeatureCollection to Drive. `verify_remote` (see export_image_to_drive)
    guards against honoring a stale SUCCEEDED op whose output no longer exists in Drive."""
    desc = safe_desc(description)
    if reattach:
        existing = find_task(ee, desc)
        if existing:
            state = existing.get("metadata", {}).get("state")
            if state in ("SUCCEEDED", "COMPLETED"):
                if not _force_reexport() and (verify_remote is None or verify_remote()):
                    log.info("table export '%s' already completed; skipping", desc)
                    return "COMPLETED"
                log.warning("table export '%s' SUCCEEDED but %s — re-exporting", desc,
                            "forced re-export" if _force_reexport() else "output missing in Drive")
            elif state in ("PENDING", "RUNNING"):
                log.info("reattaching to running table export '%s' (state=%s)", desc, state)
                return _poll_handle(_DescTask(ee, desc), desc, ee, poll_seconds,
                                    timeout_hours, kind="table export")
    task = ee.batch.Export.table.toDrive(
        collection=fc, description=desc, folder=folder, fileNamePrefix=desc,
        fileFormat=file_format)
    try:
        task.start()
    except Exception as e:  # noqa: BLE001
        raise GEETaskError(f"could not start table export '{desc}': {e}") from e
    log.info("started table export '%s' -> Drive/%s", desc, folder)
    return _poll_handle(task, desc, ee, poll_seconds, timeout_hours, kind="table export")


def get_with_retry(callable_getinfo, retries: int = 4, wait: float = 5.0):
    """Wrap a .getInfo()-style call with retry/backoff for transient EE errors."""
    last = None
    for i in range(1, retries + 1):
        try:
            return callable_getinfo()
        except Exception as e:  # noqa: BLE001
            last = e
            log.warning("EE getInfo attempt %d/%d failed: %s", i, retries, e)
            time.sleep(wait * i)
    raise GEETaskError(f"EE getInfo failed after {retries} retries: {last}")

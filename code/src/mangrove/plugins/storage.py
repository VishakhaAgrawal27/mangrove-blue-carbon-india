"""Storage backends ("drivers"), registered by name.

A backend is a factory ``fn(cfg) -> object`` exposing the durable-store interface the pipeline uses:
``push / pull / size / verify / exists / ensure_root``. The default ``rclone`` backend is the existing
rclone-backed Google Drive store. Adding S3/GCS/local-FS = implement that interface + register it here,
then set ``storage:`` in pipeline.yaml. No pipeline/runner edits.
"""
from __future__ import annotations

from ..registry import STORAGE


@STORAGE.register("rclone")
def _rclone(cfg):
    from ..drive import Drive
    return Drive(cfg.drive_remote, cfg.drive_root)

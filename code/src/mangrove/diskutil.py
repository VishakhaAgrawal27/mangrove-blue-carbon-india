"""Disk-space safety. The pipeline refuses to write large artifacts when free space
is below required*ratio, failing with a clear message instead of an opaque ENOSPC."""
from __future__ import annotations

import shutil
from pathlib import Path

from .errors import DiskSpaceError
from .logging_utils import get_logger

log = get_logger("disk")


def free_bytes(path: str | Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def require_free(path: str | Path, required_bytes: int, ratio: float = 1.3) -> None:
    """Raise DiskSpaceError unless free >= required*ratio."""
    need = int(required_bytes * ratio)
    have = free_bytes(path)
    if have < need:
        raise DiskSpaceError(
            f"Insufficient disk at {path}: need ~{human(need)} (= {ratio}x), "
            f"have {human(have)}.",
            hint="free scratch space, or point MANGROVE_PATHS__SCRATCH_ROOT elsewhere, "
                 "or sync+delete interim artifacts to Drive first.",
        )
    log.debug("disk ok at %s: have %s, need %s", path, human(have), human(need))

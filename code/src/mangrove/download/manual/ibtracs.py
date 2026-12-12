"""IBTrACS cyclone tracks (NOAA NCEI), one CSV per basin needed by the configured sites.

The basin is resolved per country from regions.yaml (India = NI, North Indian Ocean), so adding a
country with a different basin needs no source edit — just a regions.yaml entry. The URL is
templated on {basin}; filenames stay ``ibtracs.<BASIN>.list.v04r01.csv`` (NI is byte-identical to
the historical single-basin file)."""
from __future__ import annotations

from pathlib import Path

from ...config import Config
from ...logging_utils import get_logger, log_call
from ._http import download_file, drive_for, push_manual

log = get_logger("dl.ibtracs")


@log_call("download.ibtracs")
def run(cfg: Config, manifest, drive=None) -> list[Path]:
    template = cfg.datasets["manual"]["ibtracs"]["url"]
    drv = drive_for(cfg, drive)
    dests: list[Path] = []
    for basin in cfg.ibtracs_basins():
        key = f"download.ibtracs.{basin}"
        dest = cfg.path("data") / "raw" / f"ibtracs.{basin}.list.v04r01.csv"
        if manifest.is_done(key, verify_checksum=True):
            log.info("skip %s (done)", key)
            dests.append(Path(manifest.get(key)["path"]))
            continue
        download_file(template.format(basin=basin), dest, expect_min_bytes=100_000)  # multi-MB
        push_manual(drv, [dest])                          # flat at Drive root (durable)
        manifest.mark_done(key, path=dest, produced_by="ibtracs")
        dests.append(dest)
    return dests

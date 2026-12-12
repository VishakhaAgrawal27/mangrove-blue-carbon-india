"""NEX-GDDP-CMIP6 SSP1-2.6 from NASA NCCS (the scenario GEE does not host).

NCCS serves per-(model, scenario, variable, year) NetCDF over THREDDS. The filenames carry BOTH a grid
label (gn/gr/gr1) AND a dataset-version suffix (_v1.1/_v1.2/_v2.0) that varies by model — guessing them
404s. So we DISCOVER the real filenames from the per-directory THREDDS catalog.xml, then download the
exact file for each needed year. Files are clipped to the Indian coast in process.
"""
from __future__ import annotations

import re
from pathlib import Path

import requests

from ...config import Config
from ...errors import DownloadError
from ...logging_utils import get_logger, log_call
from ._http import download_many, drive_for

log = get_logger("dl.nccs")


def _years_needed(cfg) -> list[int]:
    ys = set()
    for y in cfg.raw["time"]["projection_years"]:
        ys.update(range(y - 2, y + 3))   # small window around each horizon for anomalies
    return sorted(ys)


def _catalog_nc_files(catalog_url: str, timeout: int = 60) -> list[str]:
    """All NetCDF dataset filenames listed in a THREDDS catalog.xml (no XML dep; regex on names)."""
    r = requests.get(catalog_url, timeout=timeout)
    r.raise_for_status()
    return sorted(set(re.findall(r'name="([^"]+\.nc)"', r.text)))


def _pick_for_year(names: list[str], var: str, gcm: str, year: int) -> str | None:
    """The catalog filename for one year, tolerant of grid label and version suffix."""
    pat = re.compile(rf'^{re.escape(var)}_day_{re.escape(gcm)}_ssp126_[^/]*_{year}(?:_v[\d.]+)?\.nc$')
    cands = [n for n in names if pat.match(n)]
    return sorted(cands)[-1] if cands else None      # if versions coexist, take the latest


@log_call("download.nexgddp_ssp126")
def run(cfg: Config, manifest, drive=None) -> list[Path]:
    m = cfg.datasets["manual"]["nexgddp_ssp126"]
    fs = m["fileserver_root"].rstrip("/")
    cat_root = m.get("thredds_root", fs.replace("/fileServer/", "/catalog/")).rstrip("/")
    drv = drive_for(cfg, drive)
    workers = int(cfg.raw.get("download_workers", 8))
    years = _years_needed(cfg)
    out: list[Path] = []
    tasks = []   # (key, [url], dest) for the parallel downloader
    # Phase 1 (serial, fast): one catalog listing per (gcm, var) resolves grid + version for every
    # year; build the task list (skip done; mark catalog-misses failed).
    for gcm in cfg.raw["gcms"]:
        for var in m["variables"]:
            catalog = f"{cat_root}/{gcm}/ssp126/r1i1p1f1/{var}/catalog.xml"
            try:
                names = _catalog_nc_files(catalog)
            except requests.RequestException as e:
                log.warning("nccs catalog fetch failed for %s/%s (skipping; non-fatal): %s", gcm, var, e)
                continue
            for year in years:
                key = f"download.nccs.{gcm}.{var}.{year}"
                dest = cfg.path("data") / "raw" / "nexgddp_ssp126" / f"{var}_{gcm}_{year}.nc"
                if manifest.is_done(key):
                    out.append(dest)
                    continue
                fname = _pick_for_year(names, var, gcm, year)
                if not fname:
                    manifest.mark_failed(key, f"no {var} {year} file in NCCS catalog for {gcm}")
                    log.warning("nccs %s %s %s: not in catalog (non-fatal)", gcm, var, year)
                    continue
                url = f"{fs}/{gcm}/ssp126/r1i1p1f1/{var}/{fname}"
                tasks.append((key, [url], dest))
    # Phase 2 (parallel): download all years/models concurrently + push to Drive.
    out += download_many(tasks, manifest, drv, subdir="nexgddp_ssp126", expect_min_bytes=100_000,
                         produced_by="nccs", workers=workers, timeout=120, retries=3)
    return out

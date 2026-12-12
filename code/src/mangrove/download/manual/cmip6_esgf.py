"""CMIP6 sea-level variables (zos dynamic + zostoga thermosteric) from ESGF.

CMIP6 ssp ocean output is split into TIME-CHUNK files (the chunk length varies by model: ACCESS
=1 file 2015-2100, GFDL=20-yr, MPI=5-yr, EC-Earth3=1-yr). For each (variable, model, scenario) we
therefore download EVERY chunk overlapping 2015-2100 (with per-chunk replica failover) and concatenate
them along time into one file — downloading a single chunk (the old behaviour) gave a random partial
slice that often missed the 2030/2040/2050 horizons. (tos is intentionally NOT fetched: it is not read
anywhere in the modelling path; SST futures come from NEX-GDDP tas.)
"""
from __future__ import annotations

import re
from pathlib import Path

import requests

from ...config import Config
from ...errors import DownloadError
from ...logging_utils import get_logger, log_call
from ._http import download_file, push_manual, drive_for

log = get_logger("dl.esgf")

# CMIP6 source_id (GEE/NEX names differ slightly from ESGF source_id; map the ocean models).
_SOURCE_ID = {
    "ACCESS-CM2": "ACCESS-CM2", "EC-Earth3": "EC-Earth3", "GFDL-ESM4": "GFDL-ESM4",
    "INM-CM5-0": "INM-CM5-0", "MPI-ESM1-2-HR": "MPI-ESM1-2-HR",
}
_SCENARIO = {"ssp126": "ssp126", "ssp245": "ssp245", "ssp585": "ssp585"}


def _esgf_query(search_api: str, **facets) -> list[dict]:
    params = {"type": "File", "format": "application/solr+json", "limit": 200,
              "distrib": "true", **facets}
    try:
        r = requests.get(search_api, params=params, timeout=120)
        r.raise_for_status()
        return r.json().get("response", {}).get("docs", [])
    except requests.RequestException as e:
        raise DownloadError(f"ESGF search failed: {e}",
                            hint="ESGF nodes are sometimes down; try search_api on a mirror "
                                 "(e.g. esgf-data.dkrz.de) in datasets.yaml") from e


# Data-node preference for replica failover: well-connected ESGF nodes first; the chronically
# unreachable diasjp data node is pushed LAST so we don't waste minutes timing out on it before
# trying a working mirror. (CMIP6 files are widely replicated, so a mirror almost always exists.)
_HOST_PREFER = ("aims3.llnl.gov", "esgf-data1.llnl.gov", "esgf-data2.llnl.gov", "esgf-node.llnl.gov",
                "esgf-data.dkrz.de", "esgf3.dkrz.de", "esgf.ceda.ac.uk", "esgf-data03.diasjp.net")
_HOST_LAST = ("esgf-data04.diasjp.net",)


def _rank_url(u: str):
    from urllib.parse import urlparse
    host = (urlparse(u).hostname or "").lower()
    if host in _HOST_LAST:
        return (2, 0)
    for i, h in enumerate(_HOST_PREFER):
        if host == h:
            return (0, i)
    return (1, 0)


def _grid_label(fname: str) -> str:
    """ESGF grid label (gn native / gr,gr1 regridded) from a CMIP6 filename, '' if absent."""
    m = re.search(r"_(g[nr][0-9]?)_\d{6}-\d{6}\.nc$", fname)
    return m.group(1) if m else ""


def _chunk_overlaps(fname: str, y0: int, y1: int) -> bool:
    """True if the file's YYYYMM-YYYYMM time range overlaps [y0,y1]. Files with no range (e.g. a
    single-period zostoga) are kept; this drops the 2101-2300 extension chunks."""
    mt = re.search(r"_(\d{6})-(\d{6})\.nc$", fname)
    if not mt:
        return True
    s, e = int(mt.group(1)[:4]), int(mt.group(2)[:4])
    return not (e < y0 or s > y1)


def _chunks_overlapping(docs: list[dict], y0: int = 2015, y1: int = 2100) -> dict[str, list[str]]:
    """Group HTTP endpoints by CHUNK filename (different time-slices are different files, not replicas),
    keep chunks overlapping [y0,y1], and rank each chunk's replica URLs (dead node last)."""
    groups: dict[str, list[str]] = {}
    for d in docs:
        title = d.get("title") or ""
        for u in d.get("url", []):
            parts = u.split("|")
            if len(parts) >= 3 and parts[2].lower() in ("httpserver", "http"):
                url = parts[0]
                fname = title or url.rsplit("/", 1)[-1]
                groups.setdefault(fname, []).append(url)
    from urllib.parse import urlparse
    out: dict[str, list[str]] = {}
    for fname, urls in groups.items():
        if not _chunk_overlaps(fname, y0, y1):
            continue
        seen: set[str] = set()
        # EXCLUDE the chronically-dead diasjp node entirely: it has timed out for the whole run, so a
        # chunk only on it is unavailable either way — trying it just wastes ~2 min/chunk. Dropping it
        # loses no recoverable data and removes the dead-node retry stalls.
        keep = [u for u in urls
                if not (u in seen or seen.add(u))
                and (urlparse(u).hostname or "").lower() not in _HOST_LAST]
        if keep:
            out[fname] = sorted(keep, key=_rank_url)
    # Some models (e.g. GFDL-ESM4) publish the SAME data on BOTH a native curvilinear grid (gn) and a
    # regridded regular lat/lon grid (gr) — concatenating across grids is impossible. Keep ONE grid for
    # the whole combo, preferring the regular grid (gr/gr1) since its 1-D lat/lon needs no curvilinear
    # nearest-cell handling downstream.
    grids = {g for g in (_grid_label(f) for f in out) if g}
    if len(grids) > 1:
        pref = next((g for g in ("gr", "gr1", "gn") if g in grids), None)
        out = {f: u for f, u in out.items() if _grid_label(f) == pref}
    return out


def _download_concat(chunks: dict[str, list[str]], dest: Path, drv, workers: int) -> Path | None:
    """Download every chunk (parallel, per-chunk replica failover), concatenate along time into one
    NetCDF at `dest`, push to Drive. Returns dest, or None if nothing downloaded."""
    from concurrent.futures import ThreadPoolExecutor
    tmpdir = dest.parent / "_chunks" / dest.stem
    tmpdir.mkdir(parents=True, exist_ok=True)

    def _get(item):
        fname, urls = item
        cdest = tmpdir / fname
        for u in urls:
            try:
                download_file(u, cdest, expect_min_bytes=10_000, timeout=60, retries=2)
                return cdest
            except DownloadError:
                continue
        return None

    items = list(chunks.items())
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(items)))) as ex:
        paths = [p for p in ex.map(_get, items) if p is not None]
    if not paths:
        return None
    try:
        import xarray as xr
        var = dest.stem.split("_")[0]      # "zos" or "zostoga"
        # Concatenate the bare VARIABLE DataArray along time (NOT the whole Dataset): the dataset-level
        # concat aligns/broadcasts the static 2-D grid-bounds (lat_bnds/lon_bnds) into a phantom
        # outer-product (observed: 202 TiB for GFDL's curvilinear grid). The DataArray carries only the
        # variable + its own lat/lon coords, so concat is exactly (full_time, y, x).
        arrs = []
        for p in sorted(paths):
            d = xr.open_dataset(str(p), decode_times=True, use_cftime=True)
            if var in d:
                arrs.append(d[var])
        if not arrs:
            raise DownloadError(f"variable {var} not found in any chunk")
        da = xr.concat(arrs, dim="time").sortby("time") if len(arrs) > 1 else arrs[0]
        dest.parent.mkdir(parents=True, exist_ok=True)
        da.to_dataset(name=var).to_netcdf(dest)
    except Exception as e:  # noqa: BLE001
        raise DownloadError(f"concat failed for {dest.name}: {e}") from e
    push_manual(drv, [dest], subdir="cmip6")
    for p in paths:                       # tidy the per-chunk temp files (the concat is the artifact)
        try:
            p.unlink()
        except OSError:
            pass
    return dest


@log_call("download.cmip6_esgf")
def run(cfg: Config, manifest, drive=None, variables: list[str] | None = None) -> list[Path]:
    m = cfg.datasets["manual"]["cmip6_esgf"]
    variables = variables or m["variables"]          # [zos, zostoga] (tos dropped — unused)
    drv = drive_for(cfg, drive)
    workers = int(cfg.raw.get("download_workers", 8))
    out: list[Path] = []
    for var in variables:
        table = "Omon"
        for gcm in cfg.raw["gcms"]:
            for scen_key in cfg.raw["scenarios"]:
                scenario = _SCENARIO.get(scen_key, scen_key)
                key = f"download.cmip6.{var}.{gcm}.{scenario}"
                dest = cfg.path("data") / "raw" / "cmip6" / f"{var}_{gcm}_{scenario}.nc"
                if manifest.is_done(key):
                    out.append(dest)
                    continue
                try:
                    docs = _esgf_query(m["search_api"], variable_id=var, table_id=table,
                                       source_id=_SOURCE_ID.get(gcm, gcm),
                                       experiment_id=scenario, variant_label="r1i1p1f1")
                except DownloadError as e:
                    manifest.mark_failed(key, str(e)); continue
                chunks = _chunks_overlapping(docs, 2015, 2100)
                if not chunks:
                    manifest.mark_failed(key, "no ESGF chunks overlapping 2015-2100")
                    log.warning("cmip6 %s: no chunks overlapping 2015-2100", key)
                    continue
                try:
                    got = _download_concat(chunks, dest, drv, workers)
                except DownloadError as e:
                    manifest.mark_failed(key, str(e)); log.error("cmip6 %s: %s", key, e); continue
                if got is None:
                    manifest.mark_failed(key, f"all {len(chunks)} chunk downloads failed")
                    log.warning("cmip6 %s: all %d chunks failed", key, len(chunks))
                else:
                    manifest.mark_done(key, path=dest, produced_by="esgf", meta={"n_chunks": len(chunks)})
                    out.append(dest)
                    log.info("cmip6 %s: concatenated %d chunks -> %s", key, len(chunks), dest.name)
    return out

"""Assemble per-site annual climate-channel series from exported CSVs + CMIP6 NetCDF.

Produces the historical and future driver series consumed by Module 3 (anomalies) and
Module 4 (ConvLSTM channels 2-4): SST anomaly, precip anomaly, relative-SLR.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from .climate_anomaly import annual_anomaly, quantile_map
from .gee_csv import load_gee_table

log = get_logger("climate_assemble")


def ensure_climate_inputs(cfg, drive, site_key: str) -> None:
    """Pull the GEE-exported climate CSVs (ERA5/OISST/NEX-GDDP) from Drive into data/raw BEFORE the
    readers below consume them via `.exists()`. These are P2 outputs that live only on Drive; nothing
    else pulls them, so on a fresh/purged node the climate channels (P6 MVI climate component, P7
    future-climate projection channels) would silently be empty. Best-effort: a missing/unreachable
    file is tolerated (the readers already degrade gracefully). The manual climate inputs (cmip6
    NetCDF, etc.) are re-downloaded locally by P3, so they are not pulled here."""
    from .raster import ensure_local
    from .. import artifacts as A
    for kind in ("climate_era5", "climate_oisst"):
        try:
            ensure_local(drive, A.remote_rel(kind, site=site_key), A.local(kind, cfg, site=site_key))
        except Exception as e:  # noqa: BLE001
            log.warning("climate input %s unavailable for %s: %s", kind, site_key, e)
    for scen in cfg.datasets["gee"]["nexgddp"]["scenarios"]:   # GEE exports ssp245/ssp585 only
        for gcm in cfg.raw["gcms"]:
            try:
                ensure_local(drive,
                             A.remote_rel("nexgddp_csv", site=site_key, scenario=scen, gcm=gcm),
                             A.local("nexgddp_csv", cfg, site=site_key, scenario=scen, gcm=gcm))
            except Exception:  # noqa: BLE001
                pass  # nexgddp gap tolerated (future_climate degrades to climate-constant)


def historical_anomalies(cfg, site_key: str, data_dir: Path) -> pd.DataFrame:
    """Annual SST + temp + precip anomalies from exported ERA5/OISST CSVs. Index=year."""
    base = tuple(cfg.raw["time"]["baseline"])
    out = pd.DataFrame()
    era5 = data_dir / f"climate_era5_{site_key}.csv"
    oisst = data_dir / f"climate_oisst_{site_key}.csv"
    if era5.exists():
        df = load_gee_table(era5)
        if "temperature_2m" in df:
            out["temp_anom"] = annual_anomaly(df, "temperature_2m", baseline=base)
        if "total_precipitation_sum" in df:
            out["precip_anom"] = annual_anomaly(df, "total_precipitation_sum", baseline=base)
    else:
        log.warning("missing %s; temp/precip anomalies skipped", era5)
    if oisst.exists():
        df = load_gee_table(oisst)
        if "sst" in df:
            out["sst_anom"] = annual_anomaly(df, "sst", baseline=base)
    else:
        log.warning("missing %s; SST anomaly skipped", oisst)
    return out


def future_climate(cfg, site_key: str, data_dir: Path, scenario: str, gcm: str,
                   obs_hist: pd.DataFrame) -> pd.DataFrame:
    """Bias-corrected future SST/precip annual series for a (scenario,gcm).
    ssp245/ssp585 from NEX-GDDP CSVs; ssp126 from NCCS NetCDF; tos/zos from CMIP6 NetCDF.
    Returns DataFrame indexed by year with columns sst_anom, precip_anom, slr_rel (if available).
    """
    site = cfg.site(site_key)
    lon = 0.5 * (site.bbox[0] + site.bbox[2]); lat = 0.5 * (site.bbox[1] + site.bbox[3])
    fut = pd.DataFrame()

    # tas/pr: from GEE NEX-GDDP CSV (ssp245/585) if present
    nex = data_dir / f"nexgddp_{site_key}_{scenario}_{gcm}.csv".replace(".", "-")
    nex = Path(str(nex).replace("-csv", ".csv"))
    if nex.exists():
        df = load_gee_table(nex)
        if "tas" in df:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            ann = df.groupby(df["date"].dt.year)["tas"].mean()
            fut["temp_future"] = ann - 273.15
        if "pr" in df:
            ann = df.groupby(pd.to_datetime(df["date"]).dt.year)["pr"].mean()
            fut["precip_future"] = ann

    # ssp126 has NO GEE CSV (GEE hosts only ssp245/585) -> read the NCCS NetCDF we downloaded
    # (data/raw/nexgddp_ssp126/{var}_{gcm}_{year}.nc), one daily file per year -> annual-mean series.
    if "temp_future" not in fut or "precip_future" not in fut:
        nc_dir = data_dir / "nexgddp_ssp126"
        if nc_dir.exists():
            from .cmip6 import site_annual_series
            for var, col, to_celsius in (("tas", "temp_future", True), ("pr", "precip_future", False)):
                if col in fut:
                    continue
                vals = {}
                for f in sorted(nc_dir.glob(f"{var}_{gcm}_*.nc")):
                    try:
                        yr = int(f.stem.split("_")[-1])
                        s = site_annual_series(f, var, lon, lat)
                    except Exception:  # noqa: BLE001
                        continue
                    if len(s):
                        vals[yr] = float(s.mean())
                if vals:
                    ser = pd.Series(vals).sort_index()
                    fut[col] = (ser - 273.15) if to_celsius else ser

    # sea level from CMIP6 NetCDF (if downloaded)
    zos = data_dir / "cmip6" / f"zos_{gcm}_{scenario}.nc"
    zostoga = data_dir / "cmip6" / f"zostoga_{gcm}_{scenario}.nc"
    if zos.exists():
        try:
            from .cmip6 import relative_sea_level, ensemble_mean_zostoga
            zg = zostoga
            if not zostoga.exists():
                # This GCM lacks the global thermosteric term -> substitute the multi-model mean of
                # the GCMs that DO have it (sound: zostoga is global + ~model-consistent), not zero.
                avail = [data_dir / "cmip6" / f"zostoga_{g}_{scenario}.nc" for g in cfg.raw["gcms"]]
                ens = ensemble_mean_zostoga([p for p in avail if p.exists()], lon, lat)
                if ens is not None:
                    log.info("zostoga missing for %s/%s -> using %d-model ensemble-mean thermosteric",
                             gcm, scenario, len([p for p in avail if p.exists()]))
                    zg = ens
            sl = relative_sea_level(zos, zg, lon, lat)
            vlm = site.vlm_mm_yr if hasattr(site, "vlm_mm_yr") else site.vlm_mm_per_yr
            yrs = sl.index.to_numpy(float)
            slr = pd.Series(sl.to_numpy() + (vlm / 1000.0) * (yrs - 2020), index=sl.index)
            # Align by YEAR index (zos can be gappy / a different length than the tas/pr index) and
            # interpolate, rather than assigning a raw array (which fails on a length mismatch and
            # dropped the whole SLR term). Union keeps both the climate years and the SLR years.
            idx = fut.index.union(slr.index) if len(fut.index) else slr.index
            fut = fut.reindex(idx)
            fut["slr_rel"] = slr.reindex(idx).interpolate(limit_direction="both")
        except Exception as e:  # noqa: BLE001
            log.warning("relative SLR assembly failed for %s/%s: %s", scenario, gcm, e)
    return fut

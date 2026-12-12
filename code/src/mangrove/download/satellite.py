"""Export S2 / S1 seasonal composites and Landsat annual composites to Drive.

Idempotent: each (site, year, season, sensor) export is keyed in the manifest and skipped
if already complete. Heavy rasters go to Drive via export-to-Drive (no size cap).
"""
from __future__ import annotations

from ..config import Config
from ..geometry import ee_rectangle
from ..logging_utils import get_logger, log_call
from ..process import composites as C
from .gee_export import export_image_to_drive, run_image_exports

log = get_logger("dl.satellite")


def _region(cfg, site):
    from ..geometry import buffered_bbox
    return ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))


def _aoi_mask(cfg):
    # Operational AOI = GMW-2020 dilated by buffer_km (raster mask). Restricts every export
    # to the mangrove + halo domain instead of the full bbox (drops ocean/inland pixels).
    from ..geometry import operational_mask
    return operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))


@log_call("download.s2_s1")
def export_s2_s1(ee, cfg: Config, manifest, site_key: str, years: list[int] | None = None):
    site = cfg.site(site_key)
    region = _region(cfg, site)
    mask = _aoi_mask(cfg)
    years = years or list(range(cfg.raw["time"]["s2_start"], cfg.raw["time"]["s2_end"] + 1))
    folder = cfg.drive_root
    scale = cfg.raw["gee"]["export_scale_optical"]
    poll = cfg.raw["gee"]["task_poll_seconds"]
    tout = cfg.raw["gee"]["task_timeout_hours"]
    jobs = []
    for year in years:
        for season, months in cfg.raw["seasons"].items():
            for sensor, builder in (("s2", C.s2_seasonal_composite),
                                    ("s1", C.s1_seasonal_composite)):
                key = f"export.{sensor}.{site_key}.{year}.{season}"
                if manifest.is_done(key):
                    log.info("skip %s (done)", key)
                    continue
                desc = f"{sensor}_{site_key}_{year}_{season}"
                img = builder(cfg, region, year, months).clip(region).updateMask(mask)
                jobs.append({"key": key, "desc": desc, "image": img, "region": region,
                             "scale": scale, "produced_by": desc,
                             "meta": {"drive": f"{folder}/{desc}"}})
    run_image_exports(ee, manifest, jobs, folder=folder,
                      max_pixels=cfg.raw["gee"]["export_max_pixels"],
                      poll_seconds=poll, timeout_hours=tout,
                      max_concurrent=cfg.raw["gee"].get("max_concurrent_exports", 12))


@log_call("download.landsat")
def export_landsat(ee, cfg: Config, manifest, site_key: str, years: list[int] | None = None):
    site = cfg.site(site_key)
    region = _region(cfg, site)
    mask = _aoi_mask(cfg)
    years = years or list(range(cfg.raw["time"]["landsat_start"], cfg.raw["time"]["landsat_end"] + 1))
    folder = cfg.drive_root
    scale = cfg.raw["gee"]["export_scale_landsat"]
    jobs = []
    for year in years:
        key = f"export.landsat.{site_key}.{year}"
        if manifest.is_done(key):
            log.info("skip %s (done)", key)
            continue
        desc = f"landsat_{site_key}_{year}"
        img = C.landsat_annual_composite(cfg, region, year).clip(region).updateMask(mask)
        jobs.append({"key": key, "desc": desc, "image": img, "region": region,
                     "scale": scale, "produced_by": desc,
                     "meta": {"drive": f"{folder}/{desc}"}})
    run_image_exports(ee, manifest, jobs, folder=folder,
                      max_pixels=cfg.raw["gee"]["export_max_pixels"],
                      poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                      timeout_hours=cfg.raw["gee"]["task_timeout_hours"],
                      max_concurrent=cfg.raw["gee"].get("max_concurrent_exports", 12))

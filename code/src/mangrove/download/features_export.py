"""Export the assembled per-year feature stacks needed for wall-to-wall inference.

Module 1/2 (S2/S1 30-feature image) for 2017-2025, and Module 4 (Landsat feature image)
for 2000-2025. These are the rasters that classify_raster / agb_raster run over locally.
Band order is recorded in the manifest so local inference selects features consistently.
"""
from __future__ import annotations

from ..config import Config
from ..geometry import buffered_bbox, ee_rectangle
from ..logging_utils import get_logger, log_call
from ..process import features as F
from .gee_export import run_image_exports

log = get_logger("dl.features")


def _region(cfg, site):
    return ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))


def _aoi_mask(cfg):
    # Operational AOI raster mask (GMW-2020 dilated by buffer_km); see geometry.operational_mask.
    from ..geometry import operational_mask
    return operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))


@log_call("download.s2_features")
def export_s2_feature_stacks(ee, cfg: Config, manifest, site_key: str, years=None):
    site = cfg.site(site_key)
    region = _region(cfg, site)
    mask = _aoi_mask(cfg)
    years = years or list(range(cfg.raw["time"]["s2_start"], cfg.raw["time"]["s2_end"] + 1))
    jobs = []
    for year in years:
        key = f"export.features_s2.{site_key}.{year}"
        if manifest.is_done(key):
            continue
        desc = f"feat_s2_{site_key}_{year}"
        img = F.s2_s1_feature_image(cfg, region, year).clip(region).updateMask(mask)
        bandnames = img.bandNames().getInfo()   # recorded for downstream feature indexing
        jobs.append({"key": key, "desc": desc, "image": img, "region": region,
                     "scale": cfg.raw["gee"]["export_scale_optical"], "produced_by": desc,
                     "meta": {"bands": bandnames, "drive": f"{cfg.drive_root}/{desc}.tif"}})
    run_image_exports(ee, manifest, jobs, folder=cfg.drive_root,
                      max_pixels=cfg.raw["gee"]["export_max_pixels"],
                      poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                      timeout_hours=cfg.raw["gee"]["task_timeout_hours"],
                      max_concurrent=cfg.raw["gee"].get("max_concurrent_exports", 12))


@log_call("download.landsat_features")
def export_landsat_feature_stacks(ee, cfg: Config, manifest, site_key: str, years=None):
    site = cfg.site(site_key)
    region = _region(cfg, site)
    mask = _aoi_mask(cfg)
    years = years or list(range(cfg.raw["time"]["landsat_start"], cfg.raw["time"]["landsat_end"] + 1))
    jobs = []
    for year in years:
        key = f"export.features_landsat.{site_key}.{year}"
        if manifest.is_done(key):
            continue
        desc = f"feat_ls_{site_key}_{year}"
        img = F.landsat_feature_image(cfg, region, year).clip(region).updateMask(mask)
        bandnames = img.bandNames().getInfo()   # recorded for downstream feature indexing
        jobs.append({"key": key, "desc": desc, "image": img, "region": region,
                     "scale": cfg.raw["gee"]["export_scale_landsat"], "produced_by": desc,
                     "meta": {"bands": bandnames, "drive": f"{cfg.drive_root}/{desc}.tif"}})
    run_image_exports(ee, manifest, jobs, folder=cfg.drive_root,
                      max_pixels=cfg.raw["gee"]["export_max_pixels"],
                      poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                      timeout_hours=cfg.raw["gee"]["task_timeout_hours"],
                      max_concurrent=cfg.raw["gee"].get("max_concurrent_exports", 12))

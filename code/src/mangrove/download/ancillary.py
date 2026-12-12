"""Static / ancillary GEE rasters: FABDEM (elev+slope), VIIRS NTL change, ALOS PALSAR L-band,
WorldCover, GMW labels. Exported clipped to each site AOI."""
from __future__ import annotations

from ..config import Config
from ..geometry import buffered_bbox, ee_rectangle, operational_mask
from ..logging_utils import get_logger, log_call
from .gee_export import export_image_to_drive, run_image_exports

log = get_logger("dl.ancillary")


def _export(ee, cfg, manifest, site_key, key_tag, desc, image, scale):
    site = cfg.site(site_key)
    region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
    key = f"export.{key_tag}.{site_key}"
    if manifest.is_done(key):
        log.info("skip %s (done)", key)
        return
    mask = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
    try:
        state = export_image_to_drive(
            ee, image.clip(region).updateMask(mask), description=desc, folder=cfg.drive_root,
            region=region,
            scale=scale, max_pixels=cfg.raw["gee"]["export_max_pixels"],
            poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
            timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
        manifest.mark_done(key, produced_by=desc, checksum=False, meta={"state": state})
    except Exception as e:  # noqa: BLE001
        manifest.mark_failed(key, str(e))
        log.error("export failed %s: %s", key, e)


@log_call("download.fabdem")
def export_fabdem(ee, cfg: Config, manifest, site_key: str):
    # Use the shared helper: ee.Terrain.slope on a bare .mosaic() yields an all-masked slope
    # (mosaics drop projection); _fabdem_elev_slope restores FABDEM's own projection first.
    from ..process.features import _fabdem_elev_slope
    dem, slope = _fabdem_elev_slope(cfg)
    _export(ee, cfg, manifest, site_key, "fabdem", f"fabdem_{site_key}",
            dem.addBands(slope), 30)


@log_call("download.viirs")
def export_viirs_change(ee, cfg: Config, manifest, site_key: str):
    ds = cfg.datasets["gee"]
    coll = ee.ImageCollection(ds["viirs_ntl"]["id"]).select("avg_rad")
    early = coll.filterDate("2014-01-01", "2014-12-31").median()
    late = coll.filterDate("2024-01-01", "2024-12-31").median()
    change = late.subtract(early).rename("ntl_change")
    _export(ee, cfg, manifest, site_key, "viirs", f"viirs_{site_key}", change, 463)


@log_call("download.palsar")
def export_palsar(ee, cfg: Config, manifest, site_key: str):
    """L-band HH/HV annual mosaics (2007-2010 from SAR, 2015-2021 from SAR_EPOCH)."""
    ds = cfg.datasets["gee"]
    site = cfg.site(site_key)
    region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
    mask = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
    years = list(range(2007, 2011)) + list(range(2015, 2022))
    jobs = []
    for year in years:
        cid = ds["palsar_sar"]["id"] if year <= 2010 else ds["palsar_epoch"]["id"]
        key = f"export.palsar.{site_key}.{year}"
        if manifest.is_done(key):
            continue
        coll = (ee.ImageCollection(cid)
                .filterDate(f"{year}-01-01", f"{year}-12-31").filterBounds(region))
        img = coll.mosaic().select(["HH", "HV"]).clip(region).updateMask(mask)
        desc = f"palsar_{site_key}_{year}"
        jobs.append({"key": key, "desc": desc, "image": img, "region": region,
                     "scale": 25, "produced_by": desc, "meta": {}})
    run_image_exports(ee, manifest, jobs, folder=cfg.drive_root,
                      max_pixels=cfg.raw["gee"]["export_max_pixels"],
                      poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                      timeout_hours=cfg.raw["gee"]["task_timeout_hours"],
                      max_concurrent=cfg.raw["gee"].get("max_concurrent_exports", 12))

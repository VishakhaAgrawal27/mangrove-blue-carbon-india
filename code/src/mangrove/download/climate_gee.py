"""Climate time-series extraction on GEE -> CSV to Drive.

ERA5-Land (temp, precip), OISST (SST), NEX-GDDP (tas, pr projections ssp245/ssp585).
M2 fix: ERA5-Land masks open water, so at narrow coastal AOIs we gap-fill with an
iterative focal-mean ("nearest valid land cell") before reducing over the AOI.
"""
from __future__ import annotations

from ..config import Config
from ..geometry import buffered_bbox, ee_rectangle
from ..logging_utils import get_logger, log_call
from .gee_export import export_table_to_drive

log = get_logger("dl.climate")


def _fill_coastal(img, radius_px=3, iters=2):
    """Nearest-valid-cell gap fill via repeated focal-mean (handles ERA5-Land water mask)."""
    filled = img
    for _ in range(iters):
        focal = filled.focalMean(radius_px, "circle", "pixels")
        filled = filled.unmask(focal)
    return filled


def _monthly_series_fc(ee, coll, region, bands, scale, fill=False):
    """ee.FeatureCollection of monthly per-AOI means for the given bands."""
    def reduce_img(img):
        im = ee.Image(img).select(bands)
        if fill:
            im = _fill_coastal(im)
        stats = im.reduceRegion(ee.Reducer.mean(), region, scale, maxPixels=1e9, bestEffort=True, tileScale=16)
        return ee.Feature(None, stats).set("date", ee.Image(img).date().format("YYYY-MM-dd"))
    return ee.FeatureCollection(coll.map(reduce_img))


@log_call("download.climate_series")
def export_climate_series(ee, cfg: Config, manifest, site_key: str):
    site = cfg.site(site_key)
    region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
    ds = cfg.datasets["gee"]
    folder = cfg.drive_root

    jobs = [
        ("era5", ds["era5_land"]["id"], ["temperature_2m", "total_precipitation_sum"], 11000, True),
        ("oisst", ds["oisst"]["id"], ["sst"], 28000, False),
    ]
    for tag, cid, bands, scale, fill in jobs:
        key = f"export.climate.{tag}.{site_key}"
        if manifest.is_done(key):
            log.info("skip %s (done)", key)
            continue
        coll = ee.ImageCollection(cid).filterBounds(region)
        fc = _monthly_series_fc(ee, coll, region, bands, scale, fill=fill)
        desc = f"climate_{tag}_{site_key}"
        try:
            export_table_to_drive(ee, fc, description=desc, folder=folder, file_format="CSV",
                                  poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                                  timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
            manifest.mark_done(key, produced_by=desc, checksum=False,
                               meta={"drive": f"{folder}/{desc}.csv", "coastal_fill": fill})
        except Exception as e:  # noqa: BLE001
            manifest.mark_failed(key, str(e))
            log.error("climate export failed %s: %s", key, e)


@log_call("download.nexgddp")
def export_nexgddp(ee, cfg: Config, manifest, site_key: str):
    """ssp245/ssp585 daily tas,pr aggregated to annual per-AOI mean, per GCM."""
    site = cfg.site(site_key)
    region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
    ds = cfg.datasets["gee"]["nexgddp"]
    folder = cfg.drive_root
    for scenario in ds["scenarios"]:          # ssp245, ssp585 (ssp126 via NCCS, manual)
        for gcm in cfg.raw["gcms"]:
            key = f"export.nexgddp.{site_key}.{scenario}.{gcm}"
            if manifest.is_done(key):
                continue
            coll = (ee.ImageCollection(ds["id"])
                    .filter(ee.Filter.eq("model", gcm))
                    .filter(ee.Filter.eq("scenario", scenario))
                    .filterBounds(region).select(["tas", "pr"]))

            def annual(img):
                im = ee.Image(img)
                stats = im.reduceRegion(ee.Reducer.mean(), region, 27830, maxPixels=1e9, bestEffort=True, tileScale=16)
                return ee.Feature(None, stats).set("date", im.date().format("YYYY-MM-dd"))
            fc = ee.FeatureCollection(coll.map(annual))
            desc = f"nexgddp_{site_key}_{scenario}_{gcm}".replace(".", "-")
            try:
                export_table_to_drive(ee, fc, description=desc, folder=folder, file_format="CSV",
                                      poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                                      timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
                manifest.mark_done(key, produced_by=desc, checksum=False)
            except Exception as e:  # noqa: BLE001
                manifest.mark_failed(key, str(e))
                log.error("nexgddp export failed %s: %s", key, e)

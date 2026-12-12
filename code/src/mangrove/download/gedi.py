"""GEDI L4A (AGBD) + L2A (rh98) footprint training-table export.

Per site, build a FeatureCollection of quality footprints carrying agbd + rh98 + the
predictor features sampled at each footprint, exported as CSV to Drive. Two tables:
  * gedi_<site>.csv     — S2/S1 era-median features   (Module 2, present-day AGB)
  * gedi_ls_<site>.csv  — Landsat era-median features  (Module 4, trajectory AGB)
Both carry the real `agbd` label, so each AGB model is GEDI-trained on its own sensor's
features (no cross-sensor transfer). Hibernation gap excluded by no-data. (PLAN.md §4.2/§4.4)
"""
from __future__ import annotations

from ..config import Config
from ..geometry import buffered_bbox, ee_rectangle
from ..logging_utils import get_logger, log_call
from ..process import features as F
from .gee_export import export_table_to_drive

log = get_logger("dl.gedi")


def _quality_l4a(ee, region, start, end):
    coll = (ee.ImageCollection("LARSE/GEDI/GEDI04_A_002_MONTHLY")
            .filterBounds(region).filterDate(start, end))

    def msk(img):
        return (img.updateMask(img.select("l4_quality_flag").eq(1))
                .updateMask(img.select("degrade_flag").eq(0)))
    return coll.map(msk).select(["agbd", "agbd_se"])


def _quality_l2a(ee, region, start, end):
    coll = (ee.ImageCollection("LARSE/GEDI/GEDI02_A_002_MONTHLY")
            .filterBounds(region).filterDate(start, end))

    def msk(img):
        return (img.updateMask(img.select("quality_flag").eq(1))
                .updateMask(img.select("sensitivity").gt(0.9))
                .updateMask(img.select("degrade_flag").eq(0)))
    return coll.map(msk).select(["rh98", "rh100"])


def _era_feature_image(cfg, region, sensor: str):
    """Era-representative feature image: median over the GEDI window of yearly feature stacks.
    sensor in {'s2','landsat'}."""
    import ee
    t = cfg.raw["time"]
    if sensor == "s2":
        years = range(max(t["s2_start"], 2019), t["s2_end"] + 1)
        imgs = [F.s2_s1_feature_image(cfg, region, y) for y in years]
    else:
        years = range(max(t["landsat_start"], 2019), t["landsat_end"] + 1)
        imgs = [F.landsat_feature_image(cfg, region, y) for y in years]
    # Cast every element to plain float32: per-year composites can carry different *bounded*
    # float types for the same band (Roy-harmonized L5/L7 years vs unharmonized L8/L9 years),
    # which makes median()/sample() reject the collection as non-homogeneous. toFloat() unifies.
    ic = ee.ImageCollection([ee.Image(im).toFloat() for im in imgs])
    return ic.median().toFloat()


def _export_one(ee, cfg, manifest, site_key, sensor, tag):
    site = cfg.site(site_key)
    region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
    t = cfg.raw["time"]
    start, end = ee.Date(t["gedi_start"]), ee.Date(t["gedi_end"])
    key = f"export.{tag}.{site_key}"
    if manifest.is_done(key):
        log.info("skip %s (done)", key)
        return
    l4a = _quality_l4a(ee, region, start, end).mean()
    l2a = _quality_l2a(ee, region, start, end).mean()
    feat = _era_feature_image(cfg, region, sensor)
    stack = l4a.addBands(l2a).addBands(feat).toFloat()  # uniform type for .sample()
    # Restrict GEDI training footprints to the operational AOI (GMW-2020 dilated by buffer_km)
    # so the AGB model trains on mangrove-zone footprints, not open water / far inland.
    from ..geometry import operational_mask
    aoi = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
    valid = stack.select("agbd").mask()
    samples = stack.updateMask(valid).updateMask(aoi).sample(
        region=region, scale=25, projection="EPSG:4326", geometries=True,
        dropNulls=True, numPixels=200000, seed=42, tileScale=16)  # tileScale: avoid
    # GEE "Output of image computation is too large" on big AOIs (Sundarbans GEDI footprints)
    desc = tag.replace("export.", "") + f"_{site_key}" if False else f"{tag}_{site_key}"
    desc = f"{'gedi' if sensor=='s2' else 'gedi_ls'}_{site_key}"
    try:
        bands = stack.bandNames().getInfo()
        export_table_to_drive(ee, samples, description=desc, folder=cfg.drive_root,
                              file_format="CSV",
                              poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                              timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
        manifest.mark_done(key, produced_by=desc, checksum=False,
                           meta={"drive": f"{cfg.drive_root}/{desc}.csv", "bands": bands,
                                 "note": "hibernation gap excluded by no-data"})
    except Exception as e:  # noqa: BLE001
        manifest.mark_failed(key, str(e))
        raise


@log_call("download.gedi_table")
def export_gedi_table(ee, cfg: Config, manifest, site_key: str):
    """S2/S1-feature GEDI training table (Module 2)."""
    _export_one(ee, cfg, manifest, site_key, "s2", "export.gedi")


@log_call("download.gedi_landsat_table")
def export_gedi_landsat_table(ee, cfg: Config, manifest, site_key: str):
    """Landsat-feature GEDI training table (Module 4 trajectory AGB)."""
    _export_one(ee, cfg, manifest, site_key, "landsat", "export.gedi_ls")

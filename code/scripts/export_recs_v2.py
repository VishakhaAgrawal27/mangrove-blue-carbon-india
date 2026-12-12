#!/usr/bin/env python3
"""Targeted GEE exports for the §16 recommendations, run under the NEW no-billing account
(project via MANGROVE_GEE__PROJECT; exports land on the authed account's Drive folder
'mangrove-project' = rclone gdrive3:, then unified to primary gdrive: separately).

Two products per site (6 sites; pichavaram excluded — data-limited):
  A) gedi_v2_<site>.csv  — GEDI L4A footprints (standard quality mask: l4_quality_flag==1 &
     degrade_flag==0) carrying agbd, agbd_se, GEDI sensitivity (for offline >0.98 filtering),
     the S2/S1 era-median features (same as gedi_<site>.csv) AND ALOS PALSAR L-band HH/HV
     (+ HV/HH, HH*HV) sampled at each footprint. Enables O2 L-band + GEDI-filtering recs.
  B) gmw_<site>_1996.tif and gmw_<site>_2020.tif — GMW v3 mangrove extent at the two end
     epochs, clipped to the operational AOI, for LONG-WINDOW (24-yr) O3 loss validation.

Idempotent via the EE-task reattach in gee_export (a SUCCEEDED task with output present is skipped).
  MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID python scripts/export_recs_v2.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config
from mangrove.gee_auth import init_ee
from mangrove.geometry import buffered_bbox, ee_rectangle, operational_mask
from mangrove.download.gedi import _era_feature_image
from mangrove.download.gee_export import export_table_to_drive, export_image_to_drive

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
GMW_EPOCHS = [1996, 2020]


def palsar_lband(ee, year=2020):
    """ALOS/ALOS-2 PALSAR yearly L-band mosaic -> HH, HV (DN) + HV/HH + HH*HV."""
    img = (ee.ImageCollection("JAXA/ALOS/PALSAR/YEARLY/SAR")
           .filterDate(f"{year}-01-01", f"{year+1}-01-01").mosaic().select(["HH", "HV"]).toFloat())
    hh, hv = img.select("HH"), img.select("HV")
    ratio = hv.divide(hh.add(1e-6)).rename("HVHH")
    prod = hh.multiply(hv).rename("HHxHV")
    return img.addBands(ratio).addBands(prod).rename(["pal_HH", "pal_HV", "pal_HVHH", "pal_HHxHV"])


def export_gedi_v2(ee, cfg, site_key):
    site = cfg.site(site_key)
    region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
    t = cfg.raw["time"]
    start, end = ee.Date(t["gedi_start"]), ee.Date(t["gedi_end"])
    # L4A: keep agbd, agbd_se AND sensitivity (for offline >0.98) under the standard quality mask.
    l4 = (ee.ImageCollection("LARSE/GEDI/GEDI04_A_002_MONTHLY")
          .filterBounds(region).filterDate(start, end))

    def msk(img):
        return (img.updateMask(img.select("l4_quality_flag").eq(1))
                .updateMask(img.select("degrade_flag").eq(0)))
    l4 = l4.map(msk).select(["agbd", "agbd_se", "sensitivity"]).mean()
    # L2A canopy height (same quality logic as the pipeline)
    l2 = (ee.ImageCollection("LARSE/GEDI/GEDI02_A_002_MONTHLY")
          .filterBounds(region).filterDate(start, end))
    l2 = l2.map(lambda i: i.updateMask(i.select("quality_flag").eq(1))
                .updateMask(i.select("sensitivity").gt(0.9))
                .updateMask(i.select("degrade_flag").eq(0))).select(["rh98", "rh100"]).mean()
    feat = _era_feature_image(cfg, region, "s2")
    pal = palsar_lband(ee, 2020)
    stack = l4.addBands(l2).addBands(feat).addBands(pal).toFloat()
    aoi = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
    valid = stack.select("agbd").mask()
    samples = stack.updateMask(valid).updateMask(aoi).sample(
        region=region, scale=25, projection="EPSG:4326", geometries=True,
        dropNulls=True, numPixels=200000, seed=42, tileScale=16)
    desc = f"gedi_v2_{site_key}"
    print(f"  [{site_key}] exporting {desc} (GEDI+PALSAR+sensitivity) ...", flush=True)
    export_table_to_drive(ee, samples, description=desc, folder=cfg.drive_root, file_format="CSV",
                          poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                          timeout_hours=cfg.raw["gee"]["task_timeout_hours"])


def export_gmw_epochs(ee, cfg, site_key):
    site = cfg.site(site_key)
    region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
    aoi = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
    coll = ee.ImageCollection("projects/sat-io/open-datasets/GMW/extent/GMW_V3")
    for y in GMW_EPOCHS:
        epoch = coll.filterDate(f"{y}-01-01", f"{y}-12-31")
        n = epoch.size().getInfo()
        if n == 0:
            print(f"  [{site_key}] GMW {y}: no images in collection — skipping", flush=True)
            continue
        img = epoch.mosaic().gt(0).unmask(0).updateMask(aoi).rename("mangrove").toFloat()
        desc = f"gmw_{site_key}_{y}"
        print(f"  [{site_key}] exporting {desc} (GMW v3 extent) ...", flush=True)
        export_image_to_drive(ee, img, description=desc, folder=cfg.drive_root, region=region,
                              scale=25, crs="EPSG:4326",
                              max_pixels=cfg.raw["gee"]["export_max_pixels"],
                              poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                              timeout_hours=cfg.raw["gee"]["task_timeout_hours"])


def main():
    cfg = load_config()
    ee = init_ee(cfg.gee_project)
    print(f"EE project = {cfg.gee_project}; Drive folder = {cfg.drive_root}", flush=True)
    for s in SITES:
        try:
            export_gedi_v2(ee, cfg, s)
        except Exception as e:  # noqa: BLE001
            print(f"  [{s}] gedi_v2 FAILED: {repr(e)[:200]}", flush=True)
    for s in SITES:
        try:
            export_gmw_epochs(ee, cfg, s)
        except Exception as e:  # noqa: BLE001
            print(f"  [{s}] gmw FAILED: {repr(e)[:200]}", flush=True)
    print("ALL EXPORT TASKS SUBMITTED/COMPLETED", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

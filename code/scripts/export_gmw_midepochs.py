#!/usr/bin/env python3
"""O3 EXTENSION (B1): export intermediate GMW v3 mangrove-extent epochs (2007, 2010, 2015) per site,
so the single 1996->2020 validation can become a multi-window loss trajectory.

ADDITIVE: writes NEW gmw_<site>_<year>.tif for year in {2007,2010,2015}; does NOT touch the existing
gmw_<site>_1996/2020.tif. Identical export recipe to export_recs_v2.export_gmw_epochs (GMW_V3 extent
collection, mosaic().gt(0), scale 25 m, EPSG:4326, operational AOI mask), so the new rasters share the
exact grid/format of the existing ones.

Runs GEE on the accessible NO-BILLING account only:
  MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID python code/scripts/export_gmw_midepochs.py
Exports land on that account's Drive folder (rclone gdrive3:); pull to local + primary separately.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config
from mangrove.gee_auth import init_ee
from mangrove.geometry import buffered_bbox, ee_rectangle, operational_mask
from mangrove.download.gee_export import export_image_to_drive

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
GMW_EPOCHS = [2007, 2010, 2015]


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
        print(f"  [{site_key}] exporting {desc} (GMW v3 extent, {n} tiles) ...", flush=True)
        export_image_to_drive(ee, img, description=desc, folder=cfg.drive_root, region=region,
                              scale=25, crs="EPSG:4326",
                              max_pixels=cfg.raw["gee"]["export_max_pixels"],
                              poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                              timeout_hours=cfg.raw["gee"]["task_timeout_hours"])


def main():
    cfg = load_config()
    ee = init_ee(cfg.gee_project)
    print(f"EE project = {cfg.gee_project}; Drive folder = {cfg.drive_root}", flush=True)
    assert "ivory" in str(cfg.gee_project), f"REFUSING: EE project must be the ivory account, got {cfg.gee_project}"
    for s in SITES:
        try:
            export_gmw_epochs(ee, cfg, s)
        except Exception as e:  # noqa: BLE001
            print(f"  [{s}] gmw FAILED: {repr(e)[:200]}", flush=True)
    print("GMW MID-EPOCH EXPORTS SUBMITTED/COMPLETED", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

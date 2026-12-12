"""LIGHT GEDI export for O1 density calibration (review §16): GEDI L2A canopy COVER + rh98 + a single-year
Sentinel-2 NDVI, sampled at footprints. Lets us calibrate the NDVI density thresholds (open/moderate/dense)
to actual GEDI canopy cover (FSI bands: open 10-40%, moderate 40-70%, dense >=70%). Light (3 bands, single
NDVI year) so it won't time out like the 7-year feature-median pull. Exports gedi_cover_<site>.csv to the
authed account's Drive; unify to primary separately.
  MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID python scripts/density_cover_export.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mangrove.config import load_config
from mangrove.gee_auth import init_ee
from mangrove.geometry import buffered_bbox, ee_rectangle, operational_mask
from mangrove.download.gee_export import export_table_to_drive

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def main():
    cfg = load_config(); ee = init_ee(cfg.gee_project)
    t = cfg.raw["time"]; start, end = ee.Date(t["gedi_start"]), ee.Date(t["gedi_end"])
    print("density cover export under", cfg.gee_project)
    for s in SITES:
        site = cfg.site(s)
        region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
        aoi = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
        # canopy COVER is a GEDI L2B product (not L2A); quality band = l2b_quality_flag
        l2 = (ee.ImageCollection("LARSE/GEDI/GEDI02_B_002_MONTHLY").filterBounds(region).filterDate(start, end)
              .map(lambda i: i.updateMask(i.select("l2b_quality_flag").eq(1))
                   .updateMask(i.select("sensitivity").gt(0.9)).updateMask(i.select("degrade_flag").eq(0)))
              .select(["cover"]).mean())
        s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
              .filterDate("2021-01-01", "2022-01-01")
              .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)).median())
        ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")
        stack = l2.addBands(ndvi).toFloat()
        valid = stack.select("cover").mask()
        samples = stack.updateMask(valid).updateMask(aoi).sample(
            region=region, scale=25, projection="EPSG:4326", geometries=True,
            dropNulls=True, numPixels=200000, seed=42, tileScale=16)
        desc = f"gedi_cover_{s}"
        print(f"  [{s}] exporting {desc} ...", flush=True)
        try:
            export_table_to_drive(ee, samples, description=desc, folder=cfg.drive_root, file_format="CSV",
                                  poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                                  timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
        except Exception as e:  # noqa: BLE001
            print(f"  [{s}] FAILED: {repr(e)[:160]}", flush=True)
    print("DENSITY_COVER_EXPORT_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

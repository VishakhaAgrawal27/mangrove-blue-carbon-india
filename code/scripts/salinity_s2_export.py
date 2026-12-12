"""Export dry-season Sentinel-2 bands (10-20m) per site for a FINER salinity-stress proxy than the rejected
250m ISRIC layer (review §23.1/§24). Salt crusts (hypersaline degraded mangrove -> bare flats, e.g. Muthupet)
are bright in red/SWIR. Exports salinity_s2_<site>.tif (B3,B4,B8,B11,B12 dry-season Jan-May median, 20m,
AOI-masked); indices (SI=sqrt(R*G), NDSI=(B11-B12)/(B11+B12), SWIR brightness, saltflat) computed + tested
offline by salinity_s2_test.py.
  MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID python scripts/salinity_s2_export.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mangrove.config import load_config
from mangrove.gee_auth import init_ee
from mangrove.geometry import buffered_bbox, ee_rectangle, operational_mask
from mangrove.download.gee_export import export_image_to_drive

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def main():
    cfg = load_config(); ee = init_ee(cfg.gee_project)
    print("S2 dry-season salinity export under", cfg.gee_project)
    for s in SITES:
        site = cfg.site(s); region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
        aoi = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
        s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
              .filterDate("2020-01-01", "2024-12-31").filter(ee.Filter.calendarRange(1, 5, "month"))
              .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)).median())
        img = s2.select(["B3", "B4", "B8", "B11", "B12"]).updateMask(aoi).toFloat()
        desc = f"salinity_s2_{s}"; print(f"  [{s}] exporting {desc} ...", flush=True)
        try:
            export_image_to_drive(ee, img, description=desc, folder=cfg.drive_root, region=region, scale=20,
                                  crs="EPSG:4326", max_pixels=cfg.raw["gee"]["export_max_pixels"],
                                  poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                                  timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
        except Exception as e:  # noqa: BLE001
            print(f"  [{s}] FAILED: {repr(e)[:150]}", flush=True)
    print("SALINITY_S2_EXPORT_DONE", flush=True)


if __name__ == "__main__":
    main()

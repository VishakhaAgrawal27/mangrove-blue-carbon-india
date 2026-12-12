"""Light GEE export of a candidate HYDROLOGY/SALINITY-stress proxy for the MVI (review §16/§19.3).

Muthupet's 1996->2020 loss (56%) is driven by reduced freshwater + hypersalinity — a mechanism the
current 5 MVI components miss. As a TEST proxy we export JRC Global Surface Water:
  hydro_<site>.tif : band1 = water 'occurrence' (0-100, permanence), band2 = 'change_abs' (drying<0).
Hydrological stress proxy = low/declining water permanence in the mangrove zone. Light raster (like GMW)
-> won't time out. We then TEST whether adding it lifts the long-window AUC (esp. with muthupet) before
integrating. Exports to the authed (new) account's Drive folder; unify to primary separately.
  MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID python scripts/jrc_export.py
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


def main():
    cfg = load_config(); ee = init_ee(cfg.gee_project)
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    print("JRC GSW export under", cfg.gee_project)
    for s in SITES:
        site = cfg.site(s)
        region = ee_rectangle(buffered_bbox(site, cfg.raw.get("buffer_km", 2.0)))
        aoi = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
        img = gsw.select(["occurrence", "change_abs"]).unmask(0).updateMask(aoi).toFloat()
        desc = f"hydro_{s}"
        print(f"  [{s}] exporting {desc} ...", flush=True)
        try:
            export_image_to_drive(ee, img, description=desc, folder=cfg.drive_root, region=region,
                                  scale=30, crs="EPSG:4326",
                                  max_pixels=cfg.raw["gee"]["export_max_pixels"],
                                  poll_seconds=cfg.raw["gee"]["task_poll_seconds"],
                                  timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
        except Exception as e:  # noqa: BLE001
            print(f"  [{s}] FAILED: {repr(e)[:160]}", flush=True)
    print("JRC_EXPORT_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

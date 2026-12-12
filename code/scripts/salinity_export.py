"""Export ISRIC global soil-salinity (sat-io, 250m class map 0-3) per site as a candidate MVI salinity
component (review §21). Light raster (like GMW). Then test if it lifts long-window AUC incl. muthupet.
  MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID python scripts/salinity_export.py
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mangrove.config import load_config
from mangrove.gee_auth import init_ee
from mangrove.geometry import buffered_bbox, ee_rectangle, operational_mask
from mangrove.download.gee_export import export_image_to_drive
SITES=["sundarbans","kachchh","coringa","bhitarkanika","krishna","muthupet"]
def main():
    cfg=load_config(); ee=init_ee(cfg.gee_project)
    sal=ee.ImageCollection("projects/sat-io/open-datasets/global_soil_salinity").mosaic().rename("salinity").toFloat()
    print("ISRIC salinity export under", cfg.gee_project)
    for s in SITES:
        site=cfg.site(s); region=ee_rectangle(buffered_bbox(site,cfg.raw.get("buffer_km",2.0)))
        aoi=operational_mask(cfg,cfg.raw.get("buffer_km",2.0))
        img=sal.unmask(0).updateMask(aoi)
        desc=f"salinity_{s}"; print(f"  [{s}] exporting {desc} ...",flush=True)
        try:
            export_image_to_drive(ee,img,description=desc,folder=cfg.drive_root,region=region,scale=250,
                                  crs="EPSG:4326",max_pixels=cfg.raw["gee"]["export_max_pixels"],
                                  poll_seconds=cfg.raw["gee"]["task_poll_seconds"],timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
        except Exception as e: print(f"  [{s}] FAILED: {repr(e)[:150]}",flush=True)
    print("SALINITY_EXPORT_DONE",flush=True)
main()

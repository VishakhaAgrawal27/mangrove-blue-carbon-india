"""Export Simard/CMS global-mangrove AGB (ORNL DAAC 1665, field-calibrated allometry, yr2000, 30m) per site
to cross-check our GEDI-L4A AGB low-bias (review §15.2/§21). GEE asset from gee-community-catalog.
  MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID python scripts/simard_export.py
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mangrove.config import load_config
from mangrove.gee_auth import init_ee
from mangrove.geometry import buffered_bbox, ee_rectangle
from mangrove.download.gee_export import export_image_to_drive
SITES=["sundarbans","kachchh","coringa","bhitarkanika","krishna","muthupet"]
def main():
    cfg=load_config(); ee=init_ee(cfg.gee_project)
    agb=ee.ImageCollection("projects/sat-io/open-datasets/global_mangrove_distribution/agb").mosaic().rename("simard_agb").toFloat()
    print("Simard AGB export under", cfg.gee_project)
    for s in SITES:
        site=cfg.site(s); region=ee_rectangle(buffered_bbox(site,cfg.raw.get("buffer_km",2.0)))
        desc=f"simard_agb_{s}"; print(f"  [{s}] exporting {desc} ...",flush=True)
        try:
            export_image_to_drive(ee,agb,description=desc,folder=cfg.drive_root,region=region,scale=30,
                                  crs="EPSG:4326",max_pixels=cfg.raw["gee"]["export_max_pixels"],
                                  poll_seconds=cfg.raw["gee"]["task_poll_seconds"],timeout_hours=cfg.raw["gee"]["task_timeout_hours"])
        except Exception as e: print(f"  [{s}] FAILED: {repr(e)[:150]}",flush=True)
    print("SIMARD_EXPORT_DONE",flush=True)
main()

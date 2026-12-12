"""Regenerate CORRECTED-biomass carbon-at-risk rasters ALONGSIDE the raw-GEDI-floor ones (review §24/§26).
Per pixel on the drowned mask: corrected = carbon_total + (factor-1)*biomass_C, where biomass_C =
0.47*(1+Rs)*AGB and factor is the per-site GEDI->field correction (agb_corrected.json). SOC unchanged.
Writes carbon_at_risk_corr_<site>_<ssp>.tif (keeps the existing raw carbon_at_risk_*.tif as the floor).
  python scripts/carbon_at_risk_corrected_rasters.py
"""
from __future__ import annotations
import json, glob, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, rasterio, yaml
from rasterio.warp import reproject, Resampling

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
SSPS = ["ssp126_2050", "ssp245_2050", "ssp585_2050", "ssp585_2100"]
CF = 0.47
PROJ = ROOT / "outputs/projections_sdm"


def _reproj(path, prof):
    dst = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), dst, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=s.transform, src_crs=s.crs, resampling=Resampling.bilinear)
    return dst


def _latest(patt):
    fs = sorted(glob.glob(str(ROOT / patt))); return fs[-1] if fs else None


def main():
    rs = yaml.safe_load(open(ROOT / "code/config/sites.yaml"))["sites"]
    fac = {s: d["x"] for s, d in json.loads((ROOT / "outputs/sdm/agb_corrected.json").read_text())["factors"].items()}
    nat = {ssp: {"raw": 0.0, "corr": 0.0} for ssp in SSPS}
    for s in SITES:
        af = _latest(f"outputs/carbon/agb_{s}_*.tif"); cf = _latest(f"outputs/carbon/carbon_total_{s}_*.tif")
        if not (af and cf and s in fac):
            print(f"{s}: skip"); continue
        f = fac[s]; Rs = float(rs[s]["root_to_shoot"])
        for ssp in SSPS:
            lp = PROJ / f"loss_{s}_{ssp}.tif"; rp = PROJ / f"carbon_at_risk_{s}_{ssp}.tif"
            if not (lp.exists() and rp.exists()):
                continue
            with rasterio.open(lp) as d:
                loss = d.read(1); prof = d.profile
            agb = _reproj(af, prof); ctot = _reproj(cf, prof)
            bioC = CF * (1 + Rs) * agb
            m = (loss > 0) & np.isfinite(ctot) & np.isfinite(bioC)
            corr = np.where(m, ctot + (f - 1.0) * bioC, 0).astype("float32")
            op = dict(prof); op.update(count=1, dtype="float32", compress="deflate", predictor=3, tiled=True, nodata=0)
            with rasterio.open(PROJ / f"carbon_at_risk_corr_{s}_{ssp}.tif", "w", **op) as o:
                o.write(corr, 1)
            px_ha = (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
            with rasterio.open(rp) as d:
                raw = d.read(1)
            nat[ssp]["raw"] += float(np.nansum(np.where(raw > 0, raw, 0)) * px_ha / 1e6)
            nat[ssp]["corr"] += float(np.nansum(corr) * px_ha / 1e6)
        print(f"  {s:13s}: wrote carbon_at_risk_corr_*  (factor x{f:.2f})")
    print("\nFULL-GRID national carbon-at-risk (raw floor -> corrected primary), MtC:")
    for ssp in SSPS:
        print(f"  {ssp:13s}: {nat[ssp]['raw']:.2f} -> {nat[ssp]['corr']:.2f}")
    (ROOT / "outputs/sdm/carbon_at_risk_corrected_fullgrid.json").write_text(json.dumps(nat, indent=2))
    print("saved -> outputs/sdm/carbon_at_risk_corrected_fullgrid.json ; rasters carbon_at_risk_corr_*.tif")


if __name__ == "__main__":
    main()

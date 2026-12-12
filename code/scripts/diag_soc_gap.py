#!/usr/bin/env python
"""Pre-registered consistency check for the Maxwell soil gap fill (FINDINGS F-087; P41 owner decisions 2026-10-28).

Mangrove pixels (extent == 1, finite AGB) are split into C (Maxwell soil value present) and U (no value). The fill
assumes U pixels are mangrove like C. No independent reference is on disk (the classifier was trained on GMW 2020
positives and WorldCover negatives), so this tests consistency, not accuracy:
  E  median FABDEM elevation of U inside the 10th-90th percentile range of C      (gating)
  B  median predicted AGB of U / median of C in [0.5, 2]                          (gating)
  H  share of U mapped as mangrove by GMW in any of 1996, 2007, 2010, 2015          (reported)
  D  share of U within 100 m of C, on a 3x-coarsened (~30 m) grid                   (reported)
Fill a site only if E and B hold. Elevation is read exactly as the O4/O5 scripts read it (bilinear onto the grid).
Writes outputs/sdm/diag_soc_gap.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/src")); sys.path.insert(0, str(ROOT / "code/scripts"))
from mangrove.process.raster import resample_to_grid                            # noqa: E402
from agb_correct import _reproj                                                   # noqa: E402  (bilinear path)

SITES = ["kachchh", "krishna", "bhitarkanika", "coringa", "muthupet", "sundarbans"]     # Kachchh first
SOC = ROOT / "data/raw/soc/soc.tha_tnc.mangroves.typology_m_30m_b0..100cm_2019_2020_go_epsg.4326_v1.2.tif"
EPOCHS = [1996, 2007, 2010, 2015]


def nearest(path, prof):
    dst = np.zeros((prof["height"], prof["width"]), np.uint8)
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), dst, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=s.transform, src_crs=s.crs, resampling=Resampling.nearest)
    return dst


def main():
    out = {}
    for site in SITES:
        with rasterio.open(ROOT / f"outputs/carbon/agb_v3_{site}_2025.tif") as r:
            agb = r.read(1); prof = r.profile
        with rasterio.open(ROOT / f"outputs/extent/extent_{site}_2025.tif") as e:
            ext = e.read(1)
        m = (ext == 1) & np.isfinite(agb); del ext
        cov = resample_to_grid(SOC, prof)[0] > -32768
        C, U = m & cov, m & ~cov; del cov, m
        rec = {"n_C": int(C.sum()), "n_U": int(U.sum()), "share_U": float(U.sum() / max(C.sum() + U.sum(), 1))}
        elev = _reproj(ROOT / f"data/raw/fabdem_{site}.tif", prof)
        eC, eU = elev[C & np.isfinite(elev)], elev[U & np.isfinite(elev)]; del elev
        p10, p50c, p90 = (float(x) for x in np.percentile(eC, [10, 50, 90]))
        p50u = float(np.median(eU)) if eU.size else float("nan")
        rec["E"] = {"C_p10_p50_p90_m": [round(p10, 2), round(p50c, 2), round(p90, 2)], "U_median_m": round(p50u, 2),
                    "U_p10_p90_m": [round(float(x), 2) for x in np.percentile(eU, [10, 90])] if eU.size else None,
                    "pass": bool(p10 <= p50u <= p90)}
        aC, aU = float(np.median(agb[C])), float(np.median(agb[U])) if U.any() else float("nan")
        rec["B"] = {"C_median": round(aC, 2), "U_median": round(aU, 2), "ratio": round(aU / aC, 3) if aC else None,
                    "C_mean": round(float(agb[C].mean()), 2), "U_mean": round(float(agb[U].mean()), 2) if U.any() else None}
        rec["B"]["pass"] = bool(aC > 0 and 0.5 <= aU / aC <= 2)
        del agb
        hist = np.zeros(U.shape, bool)
        for y in EPOCHS:
            f = ROOT / f"data/raw/gmw_{site}_{y}.tif"
            if f.exists():
                hist |= nearest(f, prof) == 1
        rec["H_share_U_in_GMW_1996_2015"] = float(hist[U].mean()) if U.any() else None
        del hist
        H, W = C.shape; h3, w3 = H // 3 * 3, W // 3 * 3
        Cc = C[:h3, :w3].reshape(h3 // 3, 3, w3 // 3, 3).any(axis=(1, 3))
        d = ndimage.distance_transform_edt(~Cc).astype(np.float32) * 30.0        # metres, ~30 m cells
        ur, uc = np.nonzero(U[:h3, :w3])
        du = d[ur // 3, uc // 3]
        rec["D_share_U_within_100m"] = float((du <= 100).mean()) if du.size else None
        rec["D_median_m"] = float(np.median(du)) if du.size else None
        rec["fill"] = rec["E"]["pass"] and rec["B"]["pass"]
        del C, U, Cc, d
        out[site] = rec
        print(site, json.dumps(rec), flush=True)
        (ROOT / "outputs/sdm/diag_soc_gap.json").write_text(json.dumps(out, indent=2))
    print("saved -> outputs/sdm/diag_soc_gap.json")


if __name__ == "__main__":
    main()

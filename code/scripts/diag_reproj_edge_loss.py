#!/usr/bin/env python
"""Measure FINDINGS F-088: bilinear _reproj of the AGB / carbon maps onto the (identical) extent grid turns every
mangrove pixel that borders a NaN pixel into NaN, so it drops out of every carbon sum.

Per site: is the carbon grid identical to the extent grid; mangrove pixels (extent == 1) with finite AGB read
directly vs after _reproj (the function used by o4o5_bounds_v2 / o4o5_horizons / o4o5_tidal / agb_correct); the
same for carbon_total_v3; and the share of AGB, carbon and pixels lost. Writes outputs/sdm/diag_reproj_edge_loss.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, rasterio

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
from agb_correct import _reproj                                                   # noqa: E402

SITES = ["muthupet", "krishna", "coringa", "bhitarkanika", "kachchh", "sundarbans"]


def main():
    out = {}
    for s in SITES:
        with rasterio.open(ROOT / f"outputs/extent/extent_{s}_2025.tif") as e:
            ext = e.read(1); prof = e.profile
        rec = {}
        for key, f in (("agb", f"outputs/carbon/agb_v3_{s}_2025.tif"), ("carbon", f"outputs/carbon/carbon_total_v3_{s}_2025.tif")):
            with rasterio.open(ROOT / f) as r:
                same = (r.transform == prof["transform"] and r.shape == (prof["height"], prof["width"]) and r.crs == prof["crs"])
                d = r.read(1)
            p = _reproj(ROOT / f, prof)
            m = ext == 1
            fd, fp = np.isfinite(d) & m, np.isfinite(p) & m
            both = fd & fp
            rec[key] = {"same_grid": bool(same), "extent_px": int(m.sum()), "finite_direct": int(fd.sum()),
                        "finite_reproj": int(fp.sum()), "px_lost_frac": float((fd & ~fp).sum() / max(fd.sum(), 1)),
                        "sum_lost_frac": float(1 - np.nansum(p[fp], dtype=np.float64) / np.nansum(d[fd], dtype=np.float64)),
                        "max_abs_diff_common": float(np.abs(d[both] - p[both]).max()) if both.any() else None,
                        "reproj_finite_where_direct_nan": int((fp & ~fd).sum())}
            del d, p
        out[s] = rec
        print(s, json.dumps(rec), flush=True)
    (ROOT / "outputs/sdm/diag_reproj_edge_loss.json").write_text(json.dumps(out, indent=2))
    print("saved -> outputs/sdm/diag_reproj_edge_loss.json")


if __name__ == "__main__":
    main()

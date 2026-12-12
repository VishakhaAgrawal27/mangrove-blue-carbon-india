#!/usr/bin/env python
"""Near/far-footprint map level, published vs corrected biomass map (P39 step B3 diagnostic, F-064).

F-064 is a train/predict feature mismatch: the published model trained on shot-level rh98 but the map band is a
90 m focal mean, so the published map tracked its labels only near GEDI footprints and collapsed away from
them. agb_rh98_check.map_near_far measured that on the published map. This repeats the SAME measurement
(same sampling, same 200k draw, same rng seed, same 90 m / 500 m radii, via agb_rh98_check's own helpers) on
the corrected map, so the two are directly comparable.

A ratio near 1 means the map no longer depends on footprint proximity. Writes outputs/sdm/agb_v3_near_far.json.

  python code/scripts/agb_v3_near_far.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.spatial import cKDTree

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import agb_rh98_check as K                     # reused verbatim: km_xy, R_KM, MAP_YEAR
import agb_correct as AC                       # reused verbatim: _coords

SITES = ["sundarbans", "coringa", "bhitarkanika", "krishna", "muthupet", "kachchh"]


def near_far(tif, df):
    with rasterio.open(tif) as r:
        a = r.read(1).astype(float); nod = r.nodata; T = r.transform
        if nod is not None:
            a[a == nod] = np.nan
        rows, cols = np.nonzero(np.isfinite(a))
        if rows.size == 0:
            return None
        rng = np.random.default_rng(42)
        k = rng.choice(rows.size, size=min(200000, rows.size), replace=False)
        rows, cols = rows[k], cols[k]
        xs, ys = rasterio.transform.xy(T, rows, cols)
    xs = np.asarray(xs); ys = np.asarray(ys); lat0 = float(np.nanmean(df["lat"]))
    px, py = K.km_xy(xs, ys, lat0); fx, fy = K.km_xy(df["lon"].to_numpy(), df["lat"].to_numpy(), lat0)
    d, _ = cKDTree(np.c_[fx, fy]).query(np.c_[px, py])
    v = a[rows, cols]; del a
    near, far = v[d <= K.R_KM], v[d > 0.5]
    mn = float(np.nanmean(near)) if near.size else None
    mf = float(np.nanmean(far)) if far.size else None
    return {"n_sampled_px": int(v.size), "share_px_within_90m": round(float((d <= K.R_KM).mean()), 4),
            "mean_within_90m": round(mn, 2) if mn is not None else None,
            "mean_beyond_500m": round(mf, 2) if mf is not None else None,
            "near_over_far": round(mn / mf, 3) if mn and mf else None}


def main():
    out = {"doc": __doc__.split("\n\n")[0], "map_year": K.MAP_YEAR,
           "radii": {"near_km": K.R_KM, "far_km": 0.5}, "sites": {}}
    for s in SITES:
        df = pd.read_csv(ROOT / f"data/raw/gedi_{s}.csv")
        df = df[np.isfinite(df["agbd"]) & (df["agbd"] > 0)]
        lon, lat = AC._coords(df); df = df.assign(lon=lon, lat=lat)
        rec = {}
        for tag, pat in (("published", "agb_{}_2025.tif"), ("corrected_v3", "agb_v3_{}_2025.tif")):
            p = ROOT / "outputs/carbon" / pat.format(s)
            rec[tag] = near_far(p, df) if p.exists() else {"note": f"{p.name} not present"}
        if all("near_over_far" in rec[t] and rec[t]["near_over_far"] for t in rec):
            rec["ratio_moved_toward_1"] = bool(abs(rec["corrected_v3"]["near_over_far"] - 1) <
                                               abs(rec["published"]["near_over_far"] - 1))
        out["sites"][s] = rec
        print(s, json.dumps(rec), flush=True)
    (ROOT / "outputs/sdm/agb_v3_near_far.json").write_text(json.dumps(out, indent=2))
    print("saved -> outputs/sdm/agb_v3_near_far.json")


if __name__ == "__main__":
    main()

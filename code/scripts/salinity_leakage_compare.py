#!/usr/bin/env python
"""Salinity timing test (P39 step A2): does the salinity signal precede the loss it is validated against?

The published salinity component is the Sentinel-2 dry-season median of 2020-2024, i.e. observed after the
1996-2020 Global Mangrove Watch loss it is scored against. This script re-scores the published validation
(mvi_multiwindow.py, reused verbatim) with the salinity component replaced by the same index computed from
Landsat for an EARLY period (2000-2003, before every loss window used here) and a LATE period (2020-2024,
same years as the published proxy, same sensor family as the early one). Early vs late isolates timing.

Steps
  1 PARITY: the published components must reproduce outputs/sdm/mvi_multiwindow.json at every cumulative
    and consecutive window (same rng sequence as mvi_multiwindow.main) before anything else is trusted.
  2 Landsat composites (outputs/vulnerability/si_landsat_<period>_<site>.tif, landsat_si_composite.py) are
    placed on the analysis grid by exact 3 x 3 replication (same origin, 3 x spacing) and normalised as
    mvi_add_salinity.py normalises the Sentinel-2 index: pooled 2nd-98th percentile bounds, clipped to [0, 1].
  3 All three salinity layers are restricted to the pixels where all three are valid, so every configuration
    samples identical pixels with an identical rng; the five non-salinity components are untouched, so the
    salinity-free AUC must come out identical in every configuration (checked).
  4 Windows scored: 2007-2010, 2010-2015, 2015-2020 (consecutive) and 2007-2020 (cumulative from 2007); all
    begin after the early composite period ends.

Writes outputs/sdm/salinity_leakage_compare.json only.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, rasterio

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import mvi_multiwindow as MW                                       # the published validation, reused verbatim

SAL = MW.COMPS6.index("salinity")
WINDOWS = [(2007, 2010), (2010, 2015), (2015, 2020), (2007, 2020)]


def landsat_on_grid(period, site, H, W):
    with rasterio.open(ROOT / f"outputs/vulnerability/si_landsat_{period}_{site}.tif") as d:
        a = d.read(1)
    up = np.repeat(np.repeat(a, 3, axis=0), 3, axis=1)
    if up.shape[0] < H or up.shape[1] < W:
        raise SystemExit(f"{site}/{period}: composite {a.shape} does not cover the {H}x{W} grid")
    return up[:H, :W].astype(np.float32)


def normalise(layers, common):
    pool = np.concatenate([layers[s][common[s]] for s in layers])
    lo, hi = np.nanpercentile(pool, 2), np.nanpercentile(pool, 98)
    return {s: np.where(common[s], np.clip((layers[s] - lo) / (hi - lo + 1e-9), 0, 1), np.nan).astype(np.float32)
            for s in layers}, (float(lo), float(hi))


def main():
    cache = MW.load_components()
    print(f"sites: {sorted(cache)}")

    # 1) PARITY with the published multi-window validation
    rng = np.random.default_rng(0)
    cum = MW.eval_windows(MW.CUMULATIVE, cache, rng); con = MW.eval_windows(MW.CONSECUTIVE, cache, rng)
    ref = json.loads((ROOT / "outputs/sdm/mvi_multiwindow.json").read_text())
    bad = []
    for blk, mine in (("cumulative_from_1996", cum), ("consecutive", con)):
        for w, r in mine.items():
            for k in ("auc6_equal", "auc6_supervised_cv", "auc5_equal", "n"):
                if abs(r[k] - ref[blk][w][k]) > (0 if k == "n" else 0.001):
                    bad.append((blk, w, k, r[k], ref[blk][w][k]))
    if bad:
        raise SystemExit(f"PARITY FAIL -- the published validation is not reproduced: {bad[:5]}")
    print("PARITY OK: mvi_multiwindow.json reproduced at all eight windows")

    # 2) Landsat layers on the analysis grid; 3) common valid mask
    s2 = {s: C6[SAL].astype(np.float32).copy() for s, (C6, _) in cache.items()}
    raw = {p: {s: landsat_on_grid(p, s, *C6.shape[1:]) for s, (C6, _) in cache.items()} for p in ("early", "late")}
    common = {s: np.isfinite(s2[s]) & np.isfinite(raw["early"][s]) & np.isfinite(raw["late"][s]) for s in cache}
    cov = {s: round(float(common[s].sum() / max(1, np.isfinite(s2[s]).sum())), 4) for s in cache}
    print("share of Sentinel-2-valid pixels kept in the common mask:", cov)
    L, bounds = {}, {}
    for p in ("early", "late"):
        L[p], bounds[p] = normalise(raw[p], common)
    del raw
    layers = {"sentinel2_2020_2024": {s: np.where(common[s], s2[s], np.nan).astype(np.float32) for s in cache},
              "landsat_late_2020_2024": L["late"], "landsat_early_2000_2003": L["early"]}
    del s2, L
    corr = {}
    for s in cache:
        m = common[s]; idx = np.flatnonzero(m.ravel())[::50]
        a = {k: v[s].ravel()[idx] for k, v in layers.items()}
        corr[s] = {"s2_vs_late": round(float(np.corrcoef(a["sentinel2_2020_2024"], a["landsat_late_2020_2024"])[0, 1]), 3),
                   "s2_vs_early": round(float(np.corrcoef(a["sentinel2_2020_2024"], a["landsat_early_2000_2003"])[0, 1]), 3),
                   "late_vs_early": round(float(np.corrcoef(a["landsat_late_2020_2024"], a["landsat_early_2000_2003"])[0, 1]), 3)}

    # 4) score each configuration on identical pixels and draws
    res = {}
    for name, lay in layers.items():
        for s, (C6, _) in cache.items():
            C6[SAL] = lay[s]                                  # in place; the other five bands untouched
        res[name] = MW.eval_windows(WINDOWS, cache, np.random.default_rng(0))
    ns = {w: {name: res[name][w]["n"] for name in res} for w in res["sentinel2_2020_2024"]}
    a5 = {w: {name: res[name][w]["auc5_equal"] for name in res} for w in res["sentinel2_2020_2024"]}
    same = all(len(set(v.values())) == 1 for v in ns.values()) and all(len(set(v.values())) == 1 for v in a5.values())
    if not same:
        raise SystemExit(f"configurations did not sample identical pixels: n={ns} auc5={a5}")
    print("identical samples in all configurations (n and salinity-free AUC equal)")
    delta = {w: {k: {"early_minus_late": round(res["landsat_early_2000_2003"][w][k] - res["landsat_late_2020_2024"][w][k], 3),
                     "late_minus_s2": round(res["landsat_late_2020_2024"][w][k] - res["sentinel2_2020_2024"][w][k], 3)}
                 for k in ("auc6_equal", "auc6_supervised_cv")} for w in res["sentinel2_2020_2024"]}
    out = {"doc": __doc__.split("\n\n")[0], "parity": "reproduced mvi_multiwindow.json (8 windows) to 0.001",
           "common_mask_share_of_s2_valid": cov, "landsat_norm_bounds": bounds, "layer_correlations": corr,
           "windows": [f"{a}-{b}" for a, b in WINDOWS], "results": res, "delta": delta}
    (ROOT / "outputs/sdm/salinity_leakage_compare.json").write_text(json.dumps(out, indent=2))
    for w in delta:
        print(w, {name: (res[name][w]["auc6_equal"], res[name][w]["auc6_supervised_cv"]) for name in res},
              "| auc5", res["sentinel2_2020_2024"][w]["auc5_equal"])
    print("saved -> outputs/sdm/salinity_leakage_compare.json")


if __name__ == "__main__":
    main()

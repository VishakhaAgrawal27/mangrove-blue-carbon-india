"""O3 EXTENSION (B2-B4): multi-window GMW loss trajectory.

Extends mvi_longwindow_validate.py (single 1996->2020 window) to the full set of GMW v3 epochs
{1996, 2007, 2010, 2015, 2020}. For each window the observed outcome is GMW mangrove LOSS between
the window's start and end epoch, and the static six-component vulnerability index (climate, slr,
cyclone, anthropogenic, sensitivity, salinity) is scored against it under 5-fold spatial-block CV.

Two window families are reported:
  - CUMULATIVE from 1996: [1996-2007, 1996-2010, 1996-2015, 1996-2020]  (base = mangrove in 1996)
  - CONSECUTIVE:          [1996-2007, 2007-2010, 2010-2015, 2015-2020]  (base = mangrove at start epoch)
For each window: equal-weight AUC (6-comp, PRIMARY), supervised-CV AUC (6-comp), equal-weight AUC
(5-comp, for continuity with the published 0.713 headline), and the observed loss rate.

ADDITIVE: writes NEW outputs/sdm/mvi_multiwindow.json. Requires gmw_<site>_<epoch>.tif for all epochs
(1996/2020 exist; 2007/2010/2015 from export_gmw_midepochs.py).

  python code/scripts/mvi_multiwindow.py
"""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
COMPS5 = ["climate", "slr", "cyclone", "anthropogenic", "sensitivity"]
COMPS6 = COMPS5 + ["salinity"]
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
EPOCHS = [1996, 2007, 2010, 2015, 2020]
CUMULATIVE = [(1996, 2007), (1996, 2010), (1996, 2015), (1996, 2020)]
CONSECUTIVE = [(1996, 2007), (2007, 2010), (2010, 2015), (2015, 2020)]


def _read(p):
    with rasterio.open(p) as d:
        return d.read(1), d.profile


def _on_grid(src_path, prof):
    dst = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s, 1), dst, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=s.transform, src_crs=s.crs, resampling=Resampling.nearest)
    return dst


def cv_auc(X, y, fold, weights=None, supervised=False):
    aucs = []
    for k in np.unique(fold):
        te = fold == k; tr = ~te
        if len(np.unique(y[te])) < 2 or tr.sum() < 30:
            continue
        if supervised:
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
            m.fit(X[tr], y[tr]); s = m.predict_proba(X[te])[:, 1]
        else:
            lo, rng_ = X.min(0), np.ptp(X, axis=0) + 1e-9
            Xn = (X - lo) / rng_
            s = (Xn[te] * weights).sum(1)
        aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aucs)) if aucs else np.nan


def site_window(site, y0, y1, comp_cache, n=25000, rng=None):
    """Return (X6, y, r, c) for base=mangrove@y0, loss=gone@y1. comp_cache holds per-site component stack."""
    rng = rng or np.random.default_rng(0)
    g0 = ROOT / f"data/raw/gmw_{site}_{y0}.tif"; g1 = ROOT / f"data/raw/gmw_{site}_{y1}.tif"
    if not (g0.exists() and g1.exists()):
        return None
    C6, prof = comp_cache[site]
    m0 = np.nan_to_num(_on_grid(g0, prof)) > 0.5
    m1 = np.nan_to_num(_on_grid(g1, prof)) > 0.5
    base = m0 & np.all(np.isfinite(C6), 0)
    loss = base & (~m1)
    if loss.sum() < 40 or (base & m1).sum() < 40:
        return None
    idx = np.flatnonzero(base)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    H, W = base.shape; r, c = np.unravel_index(idx, (H, W))
    X6 = C6.reshape(6, -1)[:, idx].T
    return X6, loss.ravel()[idx].astype(int), r, c


def load_components():
    cache = {}
    for s in SITES:
        comps = [ROOT / f"outputs/vulnerability/mvi_{c}_{s}.tif" for c in COMPS6]
        if not all(f.exists() for f in comps):
            print(f"  {s}: missing component rasters -> skip"); continue
        C0, prof = _read(comps[0])
        C6 = np.stack([_read(f)[0].astype(float) for f in comps])
        cache[s] = (C6, prof)
    return cache


def eval_windows(windows, cache, rng):
    res = {}
    for (y0, y1) in windows:
        Xs, ys, blk = [], [], []
        for i, s in enumerate(SITES):
            if s not in cache:
                continue
            out = site_window(s, y0, y1, cache, rng=rng)
            if out is None:
                continue
            X6, y, r, c = out
            Xs.append(X6); ys.append(y)
            blk.append((r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i)
        if not Xs:
            print(f"  window {y0}-{y1}: no data"); continue
        X6 = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
        X5 = X6[:, :5]
        auc6_eq = cv_auc(X6, y, fold, weights=np.ones(6) / 6)
        auc6_sup = cv_auc(X6, y, fold, supervised=True)
        auc5_eq = cv_auc(X5, y, fold, weights=np.ones(5) / 5)
        res[f"{y0}-{y1}"] = {"n": int(len(y)), "loss_rate": round(float(y.mean()), 4),
                             "auc6_equal": round(auc6_eq, 3), "auc6_supervised_cv": round(auc6_sup, 3),
                             "auc5_equal": round(auc5_eq, 3)}
        print(f"  {y0}-{y1}: n={len(y)} loss={y.mean()*100:5.1f}%  AUC6_eq={auc6_eq:.3f} "
              f"AUC6_sup={auc6_sup:.3f}  AUC5_eq={auc5_eq:.3f}")
    return res


def main():
    rng = np.random.default_rng(0)
    print("Loading component rasters ...")
    cache = load_components()
    print(f"sites with components: {list(cache)}")
    print("\nCUMULATIVE windows (base = mangrove 1996):")
    cum = eval_windows(CUMULATIVE, cache, rng)
    print("\nCONSECUTIVE windows (base = mangrove at start epoch):")
    con = eval_windows(CONSECUTIVE, cache, rng)
    out = {"epochs": EPOCHS, "components": COMPS6,
           "note": "static 6-component index scored vs observed GMW loss per window, 5-fold spatial-block CV; "
                   "auc5_equal continues the published single-window headline (1996-2020 equal5 = 0.713)",
           "cumulative_from_1996": cum, "consecutive": con}
    (ROOT / "outputs/sdm/mvi_multiwindow.json").write_text(json.dumps(out, indent=2))
    print("\nsaved -> outputs/sdm/mvi_multiwindow.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

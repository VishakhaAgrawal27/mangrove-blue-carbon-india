"""O3 EXTENSION: leave-one-component-out (LOCO) + leave-one-in sensitivity of the validated
six-component vulnerability index. Quantifies each component's MARGINAL contribution to the
skill against observed GMW loss, under 5-fold spatial-block CV. No new data.

For the primary window (1996-2020) and, for robustness, each cumulative-from-1996 window:
  - baseline: AUC of the full 6-component index (equal weight and supervised CV)
  - LOCO: drop one component, re-score the remaining 5 (equal + supervised); the drop in AUC is
    that component's marginal contribution (delta = baseline - dropped; positive => it helps)
  - leave-one-in: each single component's own AUC (equal = the normalised component; supervised =
    a one-feature logistic model), i.e. its stand-alone skill.

ADDITIVE: writes NEW outputs/sdm/mvi_loco.json. Reuses the exact loaders/CV of mvi_multiwindow.py.
  python code/scripts/mvi_loco.py
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
COMPS6 = ["climate", "slr", "cyclone", "anthropogenic", "sensitivity", "salinity"]
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
CUMULATIVE = [(1996, 2007), (1996, 2010), (1996, 2015), (1996, 2020)]
PRIMARY = "1996-2020"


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


def build_window(y0, y1, cache, n=25000, rng=None):
    rng = rng or np.random.default_rng(0)
    Xs, ys, blk = [], [], []
    for i, s in enumerate(SITES):
        if s not in cache:
            continue
        g0 = ROOT / f"data/raw/gmw_{s}_{y0}.tif"; g1 = ROOT / f"data/raw/gmw_{s}_{y1}.tif"
        if not (g0.exists() and g1.exists()):
            continue
        C6, prof = cache[s]
        m0 = np.nan_to_num(_on_grid(g0, prof)) > 0.5
        m1 = np.nan_to_num(_on_grid(g1, prof)) > 0.5
        base = m0 & np.all(np.isfinite(C6), 0)
        loss = base & (~m1)
        if loss.sum() < 40 or (base & m1).sum() < 40:
            continue
        idx = np.flatnonzero(base)
        if len(idx) > n:
            idx = idx[rng.choice(len(idx), n, replace=False)]
        H, W = base.shape; r, c = np.unravel_index(idx, (H, W))
        Xs.append(C6.reshape(6, -1)[:, idx].T)
        ys.append(loss.ravel()[idx].astype(int))
        blk.append((r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i)
    if not Xs:
        return None
    X6 = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
    return X6, y, fold


def loco_for_window(X6, y, fold):
    base_eq = cv_auc(X6, y, fold, weights=np.ones(6) / 6)
    base_sup = cv_auc(X6, y, fold, supervised=True)
    per = {}
    for i, c in enumerate(COMPS6):
        keep = [j for j in range(6) if j != i]
        X5 = X6[:, keep]
        drop_eq = cv_auc(X5, y, fold, weights=np.ones(5) / 5)
        drop_sup = cv_auc(X5, y, fold, supervised=True)
        Xc = X6[:, [i]]
        single_eq = cv_auc(Xc, y, fold, weights=np.ones(1))
        single_sup = cv_auc(Xc, y, fold, supervised=True)
        per[c] = {"drop_equal_auc": round(drop_eq, 3), "delta_equal": round(base_eq - drop_eq, 3),
                  "drop_supervised_auc": round(drop_sup, 3), "delta_supervised": round(base_sup - drop_sup, 3),
                  "single_equal_auc": round(single_eq, 3), "single_supervised_auc": round(single_sup, 3)}
    return {"baseline_equal_auc": round(base_eq, 3), "baseline_supervised_auc": round(base_sup, 3),
            "components": per}


def main():
    rng = np.random.default_rng(0)
    print("Loading component rasters ...")
    cache = load_components()
    print(f"sites: {list(cache)}\n")
    windows = {}
    for (y0, y1) in CUMULATIVE:
        w = build_window(y0, y1, cache, rng=rng)
        if w is None:
            print(f"  {y0}-{y1}: no data"); continue
        res = loco_for_window(*w)
        windows[f"{y0}-{y1}"] = res
        print(f"=== window {y0}-{y1}  (baseline eq={res['baseline_equal_auc']} sup={res['baseline_supervised_auc']}) ===")
        order = sorted(COMPS6, key=lambda c: -res["components"][c]["delta_supervised"])
        for c in order:
            d = res["components"][c]
            print(f"  {c:14s} dAUC_sup={d['delta_supervised']:+.3f} dAUC_eq={d['delta_equal']:+.3f} "
                  f"single_sup={d['single_supervised_auc']:.3f}")
        print()
    # robustness: mean delta across cumulative windows
    summary = {}
    for c in COMPS6:
        ds = [windows[w]["components"][c]["delta_supervised"] for w in windows]
        de = [windows[w]["components"][c]["delta_equal"] for w in windows]
        ss = [windows[w]["components"][c]["single_supervised_auc"] for w in windows]
        summary[c] = {"mean_delta_supervised": round(float(np.mean(ds)), 3),
                      "min_delta_supervised": round(float(np.min(ds)), 3),
                      "max_delta_supervised": round(float(np.max(ds)), 3),
                      "mean_delta_equal": round(float(np.mean(de)), 3),
                      "mean_single_supervised_auc": round(float(np.mean(ss)), 3)}
    out = {"components": COMPS6, "window_primary": PRIMARY,
           "note": "LOCO marginal contribution to validated GMW-loss skill; 5-fold spatial-block CV; "
                   "delta = baseline_AUC - drop_AUC (positive => component adds skill). single_* = stand-alone.",
           "per_window": windows, "summary_across_windows": summary}
    (ROOT / "outputs/sdm/mvi_loco.json").write_text(json.dumps(out, indent=2))
    print("=== SUMMARY: mean supervised marginal contribution across 4 cumulative windows (ranked) ===")
    for c in sorted(COMPS6, key=lambda c: -summary[c]["mean_delta_supervised"]):
        s = summary[c]
        print(f"  {c:14s} mean dAUC_sup={s['mean_delta_supervised']:+.3f} "
              f"[{s['min_delta_supervised']:+.3f},{s['max_delta_supervised']:+.3f}]  "
              f"stand-alone sup AUC={s['mean_single_supervised_auc']:.3f}")
    print("\nsaved -> outputs/sdm/mvi_loco.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

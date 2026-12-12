"""O3 LONG-WINDOW validation — validate the MVI against 24-yr GMW loss (review §16, §18).

Extends mvi_validate_reweight.py (which used the 2018-2025 S2 short window, where protected sites
barely changed -> little signal). Here the observed outcome is GMW v3 mangrove LOSS 1996 -> 2020,
a 24-year window with real loss to predict. Per §18 the PRIMARY is EQUAL weighting (transparent,
non-circular, InVEST-style); supervised weighting is a CROSS-VALIDATED comparison (no circularity:
weights learned only inside training folds, scored on held-out spatial blocks). Entropy + PCA also
reported. Metric = AUC under 5-fold spatial-block CV (realistic ceiling ~0.65, Boumpoulis 2025).

  python scripts/mvi_longwindow_validate.py
"""
from __future__ import annotations
import argparse, sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
COMPS = ["climate", "slr", "cyclone", "anthropogenic", "sensitivity"]
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def _read(p):
    with rasterio.open(p) as d:
        return d.read(1), d.profile


def _on_grid(src_path, prof):
    """Reproject a GMW raster onto the MVI component grid (prof)."""
    dst = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s, 1), dst, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=s.transform, src_crs=s.crs, resampling=Resampling.nearest)
    return dst


def site_pixels(site, n=25000, rng=None):
    rng = rng or np.random.default_rng(0)
    ed = ROOT / "outputs"
    g96 = ROOT / f"data/raw/gmw_{site}_1996.tif"; g20 = ROOT / f"data/raw/gmw_{site}_2020.tif"
    comps = [ed / f"vulnerability/mvi_{c}_{site}.tif" for c in COMPS]
    if not (g96.exists() and g20.exists() and all(f.exists() for f in comps)):
        return None
    C0, prof = _read(comps[0])
    C = np.stack([_read(f)[0].astype(float) for f in comps])     # (5,H,W) on MVI grid
    m96 = _on_grid(g96, prof); m20 = _on_grid(g20, prof)
    man96 = np.nan_to_num(m96) > 0.5
    man20 = np.nan_to_num(m20) > 0.5
    base = man96 & np.all(np.isfinite(C), 0)                     # was mangrove in 1996 + has components
    loss = base & (~man20)                                       # lost by 2020
    if loss.sum() < 50 or (base & man20).sum() < 50:
        return None
    idx = np.flatnonzero(base)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    H, W = base.shape; r, c = np.unravel_index(idx, (H, W))
    X = C.reshape(5, -1)[:, idx].T
    y = loss.ravel()[idx].astype(int)
    return X, y, r, c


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


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sites", nargs="+", default=SITES)
    a = ap.parse_args(argv); rng = np.random.default_rng(0)
    Xs, ys, blk = [], [], []
    for i, s in enumerate(a.sites):
        out = site_pixels(s, rng=rng)
        if out is None:
            print(f"  {s:13s}: skip (missing GMW epochs or components, or too little loss)"); continue
        X, y, r, c = out
        Xs.append(X); ys.append(y)
        b = (r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i
        blk.append(b)
        print(f"  {s:13s}: n={len(y)} long-window loss_rate={y.mean():.3f}")
    if not Xs:
        print("no data (exports/unify not complete?)"); return 2
    X = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
    print(f"\nPOOLED n={len(y)} loss_rate={y.mean():.3f}; 5-fold spatial-block CV; window=1996->2020 (GMW v3)")

    # PRIMARY: equal weighting (InVEST-style; transparent, non-circular)
    w_eq = np.ones(5) / 5
    auc_eq = cv_auc(X, y, fold, weights=w_eq)
    ent = np.array([0.1522, 0.6786, 0.1609, 0.00014, 0.00811]); ent /= ent.sum()
    auc_ent = cv_auc(X, y, fold, weights=ent)
    pca = PCA(n_components=1).fit(StandardScaler().fit_transform(X))
    w_pca = np.abs(pca.components_[0]); w_pca /= w_pca.sum()
    auc_pca = cv_auc(X, y, fold, weights=w_pca)
    auc_sup = cv_auc(X, y, fold, supervised=True)   # CV'd -> non-circular
    sup = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced")).fit(X, y)
    coef = sup.named_steps["logisticregression"].coef_[0]

    print("\nWEIGHTING vs OBSERVED LONG-WINDOW LOSS (AUC, spatial-block CV):")
    print(f"  EQUAL (PRIMARY)   : AUC={auc_eq:.3f}")
    print(f"  entropy (old)     : AUC={auc_ent:.3f}")
    print(f"  PCA               : AUC={auc_pca:.3f}")
    print(f"  SUPERVISED (CV)   : AUC={auc_sup:.3f}   std-coef={dict(zip(COMPS, coef.round(2)))}")
    od = ROOT / "outputs" / "sdm"; od.mkdir(parents=True, exist_ok=True)
    (od / "mvi_longwindow.json").write_text(json.dumps(dict(
        window="1996-2020", n=int(len(y)), loss_rate=float(y.mean()),
        auc=dict(equal=auc_eq, entropy=auc_ent, pca=auc_pca, supervised_cv=auc_sup),
        supervised_stdcoef=dict(zip(COMPS, coef.tolist()))), indent=2))
    print("  saved -> outputs/sdm/mvi_longwindow.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

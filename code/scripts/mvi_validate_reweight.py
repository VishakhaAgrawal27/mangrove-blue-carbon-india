#!/usr/bin/env python
"""O3 — validate the MVI against OBSERVED loss + replace entropy weighting.

The entropy-weighted MVI fails first-pass external validation (review §12.3: AUC 0.33-0.65, inverted at
2 sites). Entropy weights statistical VARIANCE, not ecological importance (it zeroed anthropogenic +
sensitivity). This script (review §13.4):
  1. Builds observed loss from our independent S2 extent (mangrove 2018-2020 -> not 2023-2025).
  2. Pools the 5 MVI component rasters (climate, slr, cyclone, anthropogenic, sensitivity) across sites.
  3. Compares weightings by how well they PREDICT observed loss under SPATIAL-BLOCK CV (AUC):
       (a) entropy (current);  (b) PCA;  (c) SUPERVISED (logistic regression learned on observed loss).
  4. Reports learned weights -> a validated susceptibility index.
Refs: s41598-025-85594-y (PCA>=fuzzy-AHP, validated by AUC); s41467-024-54349-0 (MCPI vs observed change);
van-Proosdij/Hijmans (spatial-block CV). CAVEAT: extent-derived loss is noisy (flicker); GMW + longer
period is the cleaner target (TODO).
"""
from __future__ import annotations
import argparse, sys, warnings, json
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, rasterio
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

COMPS = ["climate", "slr", "cyclone", "anthropogenic", "sensitivity"]


def _read(p):
    with rasterio.open(p) as d:
        return d.read(1)


def site_pixels(root, site, n=20000, rng=None):
    """Return (X[5 comps], y[loss], rows, cols) sampled within early-mangrove footprint."""
    rng = rng or np.random.default_rng(0)
    ed = root / "outputs"
    early = [ed / f"extent/extent_{site}_{y}.tif" for y in (2018, 2019, 2020)]
    late = [ed / f"extent/extent_{site}_{y}.tif" for y in (2023, 2024, 2025)]
    early = [f for f in early if f.exists()]; late = [f for f in late if f.exists()]
    comps = [ed / f"vulnerability/mvi_{c}_{site}.tif" for c in COMPS]
    if not (early and late and all(f.exists() for f in comps)):
        return None
    em = np.nanmax(np.stack([(_read(f) == 1).astype(float) for f in early]), 0)
    lm = np.nanmin(np.stack([(_read(f) == 1).astype(float) for f in late]), 0)
    lnod = np.nanmax(np.stack([np.isnan(_read(f)) for f in late]), 0)
    C = np.stack([_read(f).astype(float) for f in comps])           # (5,H,W)
    base = (em == 1) & (lnod == 0) & np.all(np.isfinite(C), 0)
    loss = base & (lm == 0)
    if loss.sum() < 50 or (base & (lm == 1)).sum() < 50:
        return None
    idx = np.flatnonzero(base)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    H, W = em.shape; r, c = np.unravel_index(idx, (H, W))
    X = C.reshape(5, -1)[:, idx].T
    y = loss.ravel()[idx].astype(int)
    return X, y, r, c


def cv_auc(X, y, fold, weights=None, supervised=False):
    aucs = []
    for k in np.unique(fold):
        te = fold == k; tr = ~te
        if len(np.unique(y[te])) < 2:
            continue
        if supervised:
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
            m.fit(X[tr], y[tr]); s = m.predict_proba(X[te])[:, 1]
        else:
            Xn = (X - X.min(0)) / (np.ptp(X, axis=0) + 1e-9)
            s = (Xn[te] * weights).sum(1)
        aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aucs)) if aucs else np.nan


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+",
                    default=["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"])
    ap.add_argument("--root", default="/scratch/your_username/mangrove")
    args = ap.parse_args(argv)
    root = Path(args.root); rng = np.random.default_rng(0)

    Xs, ys, blk, sid = [], [], [], []
    for i, s in enumerate(args.sites):
        out = site_pixels(root, s, rng=rng)
        if out is None:
            print(f"  {s:13s}: skip (no loss/components)"); continue
        X, y, r, c = out
        Xs.append(X); ys.append(y)
        # site-aware spatial blocks: 3x3 per site, offset by site index
        b = (r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i
        blk.append(b); sid += [s] * len(y)
        print(f"  {s:13s}: n={len(y)} loss_rate={y.mean():.3f}")
    if not Xs:
        print("no data"); return 2
    X = np.vstack(Xs); y = np.concatenate(ys); blk = np.concatenate(blk)
    fold = blk % 5
    print(f"\nPOOLED n={len(y)} loss_rate={y.mean():.3f}; 5-fold spatial-block CV (AUC = predicting observed loss)")

    # entropy weights from the run (review §12.1)
    ent = np.array([0.1522, 0.6786, 0.1609, 0.00014, 0.00811]); ent /= ent.sum()
    auc_ent = cv_auc(X, y, fold, weights=ent)
    # PCA weighting: |loadings| of PC1 normalized
    pca = PCA(n_components=1).fit(StandardScaler().fit_transform(X))
    w_pca = np.abs(pca.components_[0]); w_pca /= w_pca.sum()
    auc_pca = cv_auc(X, y, fold, weights=w_pca)
    auc_sup = cv_auc(X, y, fold, supervised=True)
    # supervised learned weights (full-data coefs, standardized)
    sup = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced")).fit(X, y)
    coef = sup.named_steps["logisticregression"].coef_[0]

    print(f"\nWEIGHTING vs OBSERVED LOSS (AUC, spatial-block CV):")
    print(f"  entropy (current) : AUC={auc_ent:.3f}   weights={dict(zip(COMPS, ent.round(3)))}")
    print(f"  PCA               : AUC={auc_pca:.3f}   weights={dict(zip(COMPS, w_pca.round(3)))}")
    print(f"  SUPERVISED (logreg): AUC={auc_sup:.3f}  std-coef={dict(zip(COMPS, coef.round(2)))}")
    print(f"\n  => higher AUC = better predicts observed loss. Supervised lets the DATA choose weights")
    print(f"     (turns MVI into a validated susceptibility model). CAVEAT: extent-loss noisy; redo w/ GMW.")
    out = root / "outputs" / "sdm"; out.mkdir(parents=True, exist_ok=True)
    (out / "mvi_reweight.json").write_text(json.dumps(dict(
        n=int(len(y)), loss_rate=float(y.mean()),
        auc=dict(entropy=auc_ent, pca=auc_pca, supervised=auc_sup),
        weights=dict(entropy=dict(zip(COMPS, ent.tolist())), pca=dict(zip(COMPS, w_pca.tolist())),
                     supervised_stdcoef=dict(zip(COMPS, coef.tolist())))), indent=2))
    print(f"  saved -> outputs/sdm/mvi_reweight.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

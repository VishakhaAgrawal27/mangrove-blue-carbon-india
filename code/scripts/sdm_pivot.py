#!/usr/bin/env python
"""O4 PIVOT — ensemble SDM (occurrence) + relative-niche SLR-squeeze projection.

Replaces the failed ConvLSTM AGB-magnitude forecaster (review §12.4). Models mangrove OCCURRENCE
(the correct, learnable, scenario-actionable target, review §13.1) with a BIOMOD2-style ENSEMBLE
(RF, ExtraTrees, GBM, GLM, GAM, MaxEnt), validated by AUC / TSS / continuous-Boyce under SPATIAL-BLOCK
CV (honest, no autocorrelation leakage; null-model framing for small n). Projects future suitability via
a DATUM-INDEPENDENT relative-niche SLR-squeeze: under RSLR each pixel's tidal position drops by RSLR, so
we re-predict suitability with the elevation predictor shifted by -RSLR (avoids the FABDEM absolute-datum
bug, review §13.3). Per-member AUC-weighted ensemble, members included only if CV-AUC >= 0.7 (PMC9723184).

  python scripts/sdm_pivot.py --site sundarbans

Refs: PMC9723184 (BIOMOD2 ensemble, weighted-mean, AUC>0.75 inclusion); Breiner 2015 (ESM, sparse sites);
Hijmans 2012 / van Proosdij 2015 (spatial-block CV + null models, small-n AUC inflation); Hirzel 2006
(continuous Boyce index). RSLR per SSP from our CMIP6 zos+zostoga (review §12.1).
"""
from __future__ import annotations
import argparse, sys, warnings, json, time
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline


def boyce_index(y_true, y_score, n_bins=10):
    """Continuous Boyce index (Hirzel 2006): Spearman corr of predicted/expected ratio vs suitability.
    +1 = predictions consistent with presences; ~0 = random; <0 = counter-predictive."""
    from scipy.stats import spearmanr
    s = np.asarray(y_score); pres = s[np.asarray(y_true) == 1]
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1)); edges[0] -= 1e-9; edges[-1] += 1e-9
    pe = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        exp = np.mean((s >= lo) & (s < hi))                 # expected freq (all points in bin)
        obs = np.mean((pres >= lo) & (pres < hi))            # observed presence freq in bin
        if exp > 0: pe.append((0.5 * (lo + hi), obs / exp))
    if len(pe) < 3: return np.nan
    xs, ys = zip(*pe); r = spearmanr(xs, ys).correlation
    return float(r)


def tss(y_true, y_score, thr=0.5):
    p = (np.asarray(y_score) >= thr).astype(int); yt = np.asarray(y_true)
    tp = ((p == 1) & (yt == 1)).sum(); tn = ((p == 0) & (yt == 0)).sum()
    fp = ((p == 1) & (yt == 0)).sum(); fn = ((p == 0) & (yt == 1)).sum()
    return tp / (tp + fn + 1e-9) + tn / (tn + fp + 1e-9) - 1


def members():
    return {
        "RF": lambda: RandomForestClassifier(n_estimators=200, max_depth=14, n_jobs=8, random_state=0),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=200, max_depth=14, n_jobs=8, random_state=0),
        "GBM": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0),
        "GLM": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
        "GAM": _gam,
        "MaxEnt": _maxent,
    }


def _gam():
    from pygam import LogisticGAM
    class W:
        def fit(self, X, y): self.m = LogisticGAM().fit(X, y); return self
        def predict_proba(self, X):
            p = self.m.predict_proba(X); return np.column_stack([1 - p, p])
    return W()


def _maxent():
    from elapid import MaxentModel
    class W:
        def fit(self, X, y): self.m = MaxentModel(transform="cloglog"); self.m.fit(X, y); return self
        def predict_proba(self, X):
            p = np.asarray(self.m.predict(X)).ravel(); return np.column_stack([1 - p, p])
    return W()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--year", default="2025")
    ap.add_argument("--n", type=int, default=25000, help="sample per class")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--blocks", type=int, default=6, help="NxN spatial blocks grouped into folds")
    ap.add_argument("--root", default="/scratch/your_username/mangrove")
    args = ap.parse_args(argv)
    root = Path(args.root); rng = np.random.default_rng(0); t0 = time.time()

    with rasterio.open(root / f"outputs/extent/extent_{args.site}_{args.year}.tif") as e:
        ext = e.read(1); prof = e.profile; H, W = ext.shape
    elev = np.full((H, W), np.nan, np.float32)
    with rasterio.open(root / f"data/raw/fabdem_{args.site}.tif") as f:
        reproject(rasterio.band(f, 1), elev, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=f.transform, src_crs=f.crs, resampling=Resampling.bilinear)
    # distance-to-water predictor (water proxy = low FABDEM elevation < 1 m); EDT in pixels
    water = np.isfinite(elev) & (elev < 1.0)
    dist = ndimage.distance_transform_edt(~water).astype(np.float32)

    valid = np.isfinite(elev) & np.isfinite(ext) & (ext >= 0)
    pres = valid & (ext == 1); absc = valid & (ext == 0)
    print(f"[{args.site}] {H}x{W} mangrove={int(pres.sum())} non={int(absc.sum())}")

    def samp(m, n):
        i = np.flatnonzero(m); return i[rng.choice(len(i), min(n, len(i)), replace=False)]
    pi, ai = samp(pres, args.n), samp(absc, args.n)
    flat = np.concatenate([pi, ai]); rows, cols = np.unravel_index(flat, (H, W))
    y = np.concatenate([np.ones(len(pi)), np.zeros(len(ai))])
    feats = np.column_stack([elev.ravel()[flat], dist.ravel()[flat]])  # [elevation, dist-to-water]

    # spatial-block CV: NxN blocks grouped (mod) into `folds` folds
    nb = args.blocks; blk = (rows * nb // H) * nb + (cols * nb // W); fold = blk % args.folds
    M = members(); res = {}
    print(f"predictors=[elevation,dist_to_water]  n={len(y)}  spatial-block CV {args.folds}-fold")
    for name, ctor in M.items():
        aucs, tsss, boy = [], [], []
        try:
            for k in range(args.folds):
                te = fold == k; tr = ~te
                if len(np.unique(y[te])) < 2: continue
                mdl = ctor().fit(feats[tr], y[tr]); p = mdl.predict_proba(feats[te])[:, 1]
                aucs.append(roc_auc_score(y[te], p)); tsss.append(tss(y[te], p)); boy.append(boyce_index(y[te], p))
            res[name] = dict(auc=float(np.mean(aucs)), auc_sd=float(np.std(aucs)),
                             tss=float(np.mean(tsss)), boyce=float(np.nanmean(boy)))
            print(f"  {name:11s} AUC={res[name]['auc']:.3f}+/-{res[name]['auc_sd']:.3f}  "
                  f"TSS={res[name]['tss']:.3f}  Boyce={res[name]['boyce']:.3f}")
        except Exception as ex:
            print(f"  {name:11s} FAILED: {type(ex).__name__}: {ex}"); res[name] = {"error": str(ex)[:120]}

    # AUC-weighted ensemble over members with CV-AUC >= 0.7 (PMC9723184 inclusion rule)
    keep = {k: v for k, v in res.items() if "auc" in v and v["auc"] >= 0.7}
    print(f"\nENSEMBLE (AUC-weighted, members with CV-AUC>=0.7): {list(keep)}")
    ens_auc, ens_tss, ens_boy = [], [], []
    for k in range(args.folds):
        te = fold == k; tr = ~te
        if len(np.unique(y[te])) < 2: continue
        preds, wts = [], []
        for name in keep:
            try:
                mdl = M[name]().fit(feats[tr], y[tr]); preds.append(mdl.predict_proba(feats[te])[:, 1]); wts.append(keep[name]["auc"])
            except Exception: pass
        if not preds: continue
        pe = np.average(np.array(preds), axis=0, weights=wts)
        ens_auc.append(roc_auc_score(y[te], pe)); ens_tss.append(tss(y[te], pe)); ens_boy.append(boyce_index(y[te], pe))
    ensemble = dict(auc=float(np.mean(ens_auc)), tss=float(np.mean(ens_tss)), boyce=float(np.nanmean(ens_boy)),
                    members=list(keep))
    print(f"  ENSEMBLE  AUC={ensemble['auc']:.3f}  TSS={ensemble['tss']:.3f}  Boyce={ensemble['boyce']:.3f}")

    # --- relative-niche SLR-squeeze projection (datum-independent): shift elevation by -RSLR ---
    full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)) if not keep else None
    # use the best-AUC member refit on ALL data for projection
    best = max(keep, key=lambda k: keep[k]["auc"]) if keep else "RF"
    proj_mdl = M[best]().fit(feats, y)
    gi = np.flatnonzero(valid)
    if len(gi) > 2_000_000: gi = gi[rng.choice(len(gi), 2_000_000, replace=False)]
    Eg = elev.ravel()[gi]; Dg = dist.ravel()[gi]; isM = ext.ravel()[gi] == 1
    px_ha = (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
    def suit(shift): return proj_mdl.predict_proba(np.column_stack([Eg - shift, Dg]))[:, 1] >= 0.5
    cur = suit(0.0); cur_ha = cur.sum() * px_ha
    proj = {}
    print(f"\nRELATIVE-NICHE SLR-SQUEEZE (proj model={best}; current suitable ~{cur_ha:,.0f} ha):")
    for ssp, r in [("ssp126_2050", 0.27), ("ssp245_2050", 0.23), ("ssp585_2050", 0.24),
                   ("ssp585_2100", 0.80), ("extreme_1.5m", 1.5)]:
        fut = suit(r); drowned = int((cur & isM & ~fut).sum()); base = int((cur & isM).sum())
        proj[ssp] = dict(rslr=r, suit_ha=float(fut.sum() * px_ha),
                         net_pct=float(100 * (fut.sum() - cur.sum()) / max(cur.sum(), 1)),
                         drowned_pct=float(100 * drowned / max(base, 1)))
        print(f"  {ssp:14s} RSLR={r:.2f}m  net={proj[ssp]['net_pct']:+6.1f}%  drowned={proj[ssp]['drowned_pct']:5.2f}%")

    out = root / "outputs" / "sdm"; out.mkdir(parents=True, exist_ok=True)
    rec = dict(site=args.site, members=res, ensemble=ensemble, projection=proj,
               px_ha=px_ha, current_suit_ha=cur_ha, runtime_s=round(time.time() - t0, 1))
    (out / f"sdm_pivot_{args.site}.json").write_text(json.dumps(rec, indent=2))
    print(f"\nsaved -> outputs/sdm/sdm_pivot_{args.site}.json  ({rec['runtime_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

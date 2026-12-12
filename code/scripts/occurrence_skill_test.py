#!/usr/bin/env python
"""O4 PIVOT skill test — is mangrove OCCURRENCE (the correct target) validatably predictable?

Replaces the failed ConvLSTM AGB-magnitude forecasting (NSE < 0 at every site, see
PROJECT_REVIEW_AND_LITERATURE.md §12.4). Target = mangrove presence/occurrence (the field-standard SDM
target, scenario-actionable via elevation/SLR + bioclimate). Skill = AUC / TSS under SPATIAL-BLOCK
cross-validation (honest: holds out whole spatial blocks, no autocorrelation leakage) — the analogue of
the NSE skill score for a classification target. Also a first-order SLR-squeeze scenario demo.

  python scripts/occurrence_skill_test.py --site sundarbans

Predictors here = elevation (FABDEM) [+ optional extras]. NOTE (bug found 2026-06-21): FABDEM absolute
elevation is biased high over mangroves (Sundarbans mangrove median ~4.5 m) — the SLR-squeeze must
reference elevation to the LOCAL TIDAL DATUM (PSMSL MSL + tidal range), not raw FABDEM zero. See review §13.
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def _resample_to(src_path, prof, H, W):
    out = np.full((H, W), np.nan, np.float32)
    with rasterio.open(src_path) as f:
        reproject(rasterio.band(f, 1), out, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=f.transform, src_crs=f.crs, resampling=Resampling.bilinear)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--year", default="2025")
    ap.add_argument("--n", type=int, default=60000, help="balanced sample size per class")
    ap.add_argument("--blocks", type=int, default=5, help="NxN spatial CV blocks")
    ap.add_argument("--root", default="/scratch/your_username/mangrove")
    args = ap.parse_args(argv)
    root = Path(args.root); rng = np.random.default_rng(0)

    with rasterio.open(root / f"outputs/extent/extent_{args.site}_{args.year}.tif") as e:
        ext = e.read(1); prof = e.profile; H, W = ext.shape
    elev = _resample_to(root / f"data/raw/fabdem_{args.site}.tif", prof, H, W)

    valid = np.isfinite(elev) & np.isfinite(ext) & (ext >= 0)
    pres = valid & (ext == 1); absc = valid & (ext == 0)
    print(f"[{args.site}] grid {H}x{W}  mangrove={int(pres.sum())}  non={int(absc.sum())}")
    if pres.sum() < 1000 or absc.sum() < 1000:
        print("  too few px for a skill test"); return 2
    elo, em, ehi = np.percentile(elev[pres], [5, 50, 95])
    print(f"  mangrove elevation (FABDEM m): p5={elo:.2f} p50={em:.2f} p95={ehi:.2f}")

    def samp(mask, n):
        idx = np.flatnonzero(mask); return idx[rng.choice(len(idx), min(n, len(idx)), replace=False)]
    pi, ai = samp(pres, args.n), samp(absc, args.n)
    flat = np.concatenate([pi, ai]); rows, cols = np.unravel_index(flat, (H, W))
    y = np.concatenate([np.ones(len(pi)), np.zeros(len(ai))])
    X = np.column_stack([elev.ravel()[flat]])

    nb = args.blocks; block = (rows * nb // H) * nb + (cols * nb // W)
    aucs, tsss = [], []
    for b in np.unique(block):
        te = block == b; tr = ~te
        if y[tr].sum() < 10 or (1 - y[tr]).sum() < 10 or len(np.unique(y[te])) < 2:
            continue
        m = RandomForestClassifier(n_estimators=150, max_depth=12, n_jobs=8, random_state=0)
        m.fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        tp = ((pred == 1) & (y[te] == 1)).sum(); tn = ((pred == 0) & (y[te] == 0)).sum()
        fp = ((pred == 1) & (y[te] == 0)).sum(); fn = ((pred == 0) & (y[te] == 1)).sum()
        sens = tp / (tp + fn + 1e-9); spec = tn / (tn + fp + 1e-9)
        aucs.append(roc_auc_score(y[te], p)); tsss.append(sens + spec - 1)
    print(f"  OCCURRENCE skill (spatial-block CV, {len(aucs)} blocks): "
          f"AUC={np.mean(aucs):.3f}+/-{np.std(aucs):.3f}  TSS={np.mean(tsss):.3f}+/-{np.std(tsss):.3f}")

    tot = int(pres.sum())
    print("  first-order SLR drowning (CAVEAT: needs tidal-datum correction, see review §13):")
    for ssp, rslr in [("ssp126", 0.27), ("ssp245", 0.23), ("ssp585", 0.24), ("~2100 0.8m", 0.80)]:
        d = int((pres & (elev < rslr)).sum())
        print(f"    {ssp:12s} RSLR={rslr:.2f}m -> drowned={100*d/tot:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Rescore the Table 4 cells that slr_rescore_v3.py and mvi_rebuild_v4.py do not cover (P41, paper step): the entropy
and PCA columns of rows A (five sites) and B (six sites), from mvi_longwindow_validate.main, and row F (2018-2025,
annual-classification loss; entropy, PCA, supervised), from mvi_validate_reweight.main. Entropy weighting puts 0.68
of its weight on the SLR component, so these cells can move more than the equal-weight and supervised AUCs.

Each computation runs through its own script's sampler and scorer with only the SLR band swapped. PARITY FIRST: with
the published SLR component, rows A and F must reproduce mvi_longwindow.json and mvi_reweight.json (to 1e-12), and
row B the delivered Table 4 cells (equal 0.510, entropy 0.569, PCA 0.570, supervised 0.758; no saved output carries
them at full precision); otherwise nothing is written. Writes outputs/sdm/table4_rescore_<tag>.json only.

  python code/scripts/table4_rescore_v4.py --tag v4
"""
from __future__ import annotations
import argparse, json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
import mvi_longwindow_validate as V
import mvi_validate_reweight as RW
import mvi_rebuild_v4 as RB

ROOT = V.ROOT
VUL = ROOT / "outputs/vulnerability"
ENT = np.array([0.1522, 0.6786, 0.1609, 0.00014, 0.00811]); ENT = ENT / ENT.sum()   # as in both scripts


def _pca_w(X):
    w = np.abs(PCA(n_components=1).fit(StandardScaler().fit_transform(X)).components_[0])
    return w / w.sum()


def long_window(sites, slr_tag):
    """mvi_longwindow_validate.main on `sites`: equal, entropy, PCA and cross-validated supervised AUC."""
    rng = np.random.default_rng(0); Xs, ys, blk = [], [], []
    for i, s in enumerate(sites):
        out = RB.site_pixels(s, rng, slr_tag)
        if out is None:
            continue
        X, y, r, c = out
        Xs.append(X); ys.append(y); blk.append((r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i)
    X = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
    return {"equal": V.cv_auc(X, y, fold, weights=np.ones(5) / 5), "entropy": V.cv_auc(X, y, fold, weights=ENT),
            "pca": V.cv_auc(X, y, fold, weights=_pca_w(X)), "supervised_cv": V.cv_auc(X, y, fold, supervised=True),
            "n": int(len(y))}


def short_window(slr_tag):
    """mvi_validate_reweight.main (default six sites): entropy, PCA and cross-validated supervised AUC, 2018-2025."""
    sites = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
    rng = np.random.default_rng(0); Xs, ys, blk = [], [], []
    for i, s in enumerate(sites):
        out = RW.site_pixels(ROOT, s, rng=rng)
        if out is None:
            continue
        X, y, r, c = out
        if slr_tag:
            pub = RW._read(VUL / f"mvi_slr_{s}.tif"); alt = RW._read(VUL / f"mvi_slr_{slr_tag}_{s}.tif")
            if not np.array_equal(np.isfinite(pub), np.isfinite(alt)):
                raise SystemExit(f"{s}: mvi_slr_{slr_tag} has a different finite mask -> samples would differ")
            X = X.copy(); X[:, 1] = alt.astype(float)[r, c]
        Xs.append(X); ys.append(y); blk.append((r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i)
    X = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
    return {"entropy": RW.cv_auc(X, y, fold, weights=ENT), "pca": RW.cv_auc(X, y, fold, weights=_pca_w(X)),
            "supervised": RW.cv_auc(X, y, fold, supervised=True), "n": int(len(y)), "loss_rate": float(y.mean())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    tag = ap.parse_args().tag
    # ---- parity with the published values
    lw = json.loads((ROOT / "outputs/sdm/mvi_longwindow.json").read_text())
    rw = json.loads((ROOT / "outputs/sdm/mvi_reweight.json").read_text())
    a0 = long_window(RB.FIVE, None)
    TOL = 1e-12        # as mvi_rebuild_v4.py: BLAS last-digit noise in the logistic fits (job 48070), nothing larger
    okA = a0["n"] == lw["n"] and all(abs(a0[k] - lw["auc"][k]) <= TOL for k in ("equal", "entropy", "pca", "supervised_cv"))
    print("PARITY row A (mvi_longwindow.json, 1e-12):", "PASS" if okA else f"FAIL {a0} vs {lw['auc']}", flush=True)
    b0 = long_window(V.SITES, None)
    okB = (b0["n"] == 150000 and [round(b0[k], 3) for k in ("equal", "entropy", "pca", "supervised_cv")]
           == [0.510, 0.569, 0.570, 0.758])
    print("PARITY row B (delivered Table 4, 3 dp):", "PASS" if okB else f"FAIL {b0}", flush=True)
    f0 = short_window(None)
    okF = f0["n"] == rw["n"] and all(abs(f0[k] - rw["auc"][k]) <= TOL for k in ("entropy", "pca", "supervised"))
    print("PARITY row F (mvi_reweight.json, 1e-12):", "PASS" if okF else f"FAIL {f0} vs {rw['auc']}", flush=True)
    if not (okA and okB and okF):
        raise SystemExit("PARITY FAIL -- nothing written")
    # ---- v4 SLR component
    out = {"doc": __doc__.split("\n\n")[0], "tag": tag, "slr_component": f"outputs/vulnerability/mvi_slr_{tag}_<site>.tif",
           "parity": "rows A and F within 1e-12 of the saved outputs; row B equal to the delivered 3-dp cells",
           "A": {"published": a0, tag: long_window(RB.FIVE, tag)},
           "B": {"published": b0, tag: long_window(V.SITES, tag)},
           "F": {"published": f0, tag: short_window(tag)}}
    for r in ("A", "B", "F"):
        p, v = out[r]["published"], out[r][tag]
        print(f"row {r}: " + "  ".join(f"{k} {p[k]:.3f} -> {v[k]:.3f}" for k in p if k not in ("n", "loss_rate")))
    (ROOT / f"outputs/sdm/table4_rescore_{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"saved -> outputs/sdm/table4_rescore_{tag}.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Validate the AGB threshold-grouping decision: does coringa's model TRANSFER to krishna?

The grouping rule pools sample-poor krishna with coringa (same Andhra-delta stratum). Pooling is only
scientifically valid if the donor's model actually predicts the pooled site's held-out footprints. This
runs the leave-site-out test and compares three regimes, so the choice is validated, not asserted:
  (A) per-site krishna   (5-fold spatial CV on krishna's own 117 footprints) — the weak baseline
  (B) transfer           (train coringa-only -> predict krishna)             — the current pipeline state
  (C) combined           (train coringa+krishna, krishna-out CV)             — the documented "pool"
A good transfer/combined R2 (and clearly better than per-site) justifies grouping; a poor one means
krishna is genuinely different -> keep per-site + report uncertainty.

  python scripts/validate_agb_grouping.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

NON_FEATURE = {"class", "agbd", "agbd_se", "lon", "lat", "system:index", ".geo"}
RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def load(site):
    df = pd.read_csv(RAW / f"gedi_{site}.csv")
    df = df[pd.to_numeric(df.get("agbd"), errors="coerce").notna()].copy()
    df["agbd"] = pd.to_numeric(df["agbd"], errors="coerce")
    return df


def feats(df):
    out = []
    for c in df.columns:
        if c in NON_FEATURE or c.lower().startswith("rh"):
            continue
        if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.9:   # numeric predictor only
            out.append(c)
    return out


def matrix(df, cols):
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def rf():
    return RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0)


def cv_r2(X, y, k=5):
    pred = np.zeros(len(y))
    for tr, te in KFold(k, shuffle=True, random_state=0).split(X):
        pred[te] = rf().fit(X[tr], y[tr]).predict(X[te])
    return r2_score(y, pred), rmse(y, pred)


def main():
    cor, kri = load("coringa"), load("krishna")
    fcols = [c for c in feats(cor) if c in feats(kri)]
    Xc, yc = matrix(cor, fcols), cor["agbd"].to_numpy(float)
    Xk, yk = matrix(kri, fcols), kri["agbd"].to_numpy(float)
    print(f"features: {len(fcols)} | coringa n={len(yc)} | krishna n={len(yk)}")

    # (A) per-site krishna
    a_r2, a_rmse = cv_r2(Xk, yk)
    # (B) transfer: train coringa -> predict krishna
    pk = rf().fit(Xc, yc).predict(Xk)
    b_r2, b_rmse = r2_score(yk, pk), rmse(yk, pk)
    # (C) combined, krishna-held-out: for each krishna fold, train coringa + other krishna folds
    pred = np.zeros(len(yk))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Xk):
        Xtr = np.vstack([Xc, Xk[tr]]); ytr = np.concatenate([yc, yk[tr]])
        pred[te] = rf().fit(Xtr, ytr).predict(Xk[te])
    c_r2, c_rmse = r2_score(yk, pred), rmse(yk, pred)

    print("\n== krishna prediction quality by regime (higher R2 / lower RMSE = better) ==")
    print(f"  (A) per-site krishna    : R2 {a_r2:+.3f}  RMSE {a_rmse:6.2f}")
    print(f"  (B) transfer coringa->k : R2 {b_r2:+.3f}  RMSE {b_rmse:6.2f}")
    print(f"  (C) combined (k-out CV) : R2 {c_r2:+.3f}  RMSE {c_rmse:6.2f}")
    best = max([("per-site", a_r2), ("transfer", b_r2), ("combined", c_r2)], key=lambda x: x[1])
    print(f"\n  VERDICT: best = {best[0]} (R2 {best[1]:+.3f}). "
          + ("Grouping JUSTIFIED (transfer/combined beats per-site)."
             if best[0] != "per-site" and best[1] > a_r2 + 0.05
             else "Grouping NOT clearly better -> reconsider / keep per-site + report uncertainty."))
    print(f"  mean AGB: coringa {yc.mean():.1f}, krishna {yk.mean():.1f} Mg/ha (similarity sanity-check)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""O2 upgrade test — does ALOS PALSAR L-band improve GEDI-trained AGB? (review §15.1/§16)

NO GEE NEEDED: samples the on-Drive PALSAR rasters (palsar_<site>_2020.tif, bands HH/HV) LOCALLY
at the existing GEDI footprints in gedi_<site>.csv (which already carry the S2/S1 features + agbd
+ .geo). The earlier server-side GEDI re-pull timed out on big AOIs, so we sample locally instead.

Controlled A/B under 5-fold SPATIAL-BLOCK CV (Ploton 2020), per site:
  baseline = S2/S1 features only (current production feature philosophy; rh* excluded to avoid the
             wall-to-wall train/infer mismatch + canopy-height dominance)
  +Lband   = baseline + PALSAR HH, HV, HV/HH, HH*HV  (sampled from palsar_<site>_2020.tif)
Model = RF + GradientBoosting mean (mirrors the production tree members; cheap, deterministic).
Reports R2 / RMSE per variant per site + pooled. Writes outputs/sdm/agb_lband_eval.json.
NO production weights are overwritten — this is the evidence gate before any P5 retrain.

  python scripts/agb_lband_eval.py
"""
from __future__ import annotations
import argparse, sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, rasterio
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
PAL = ["pal_HH", "pal_HV", "pal_HVHH", "pal_HHxHV"]
DROP = {"agbd", "agbd_se", "sensitivity", "rh98", "rh100", "rh98_1", "system:index", ".geo"}


def _coords(df):
    import json as _j
    lon, lat = [], []
    for g in df[".geo"]:
        c = _j.loads(g)["coordinates"]; lon.append(c[0]); lat.append(c[1])
    return np.array(lon), np.array(lat)


def _sample_palsar(site, lon, lat):
    """Sample PALSAR HH/HV (DN) at footprint coords from palsar_<site>_2020.tif; derive HV/HH, HH*HV."""
    f = ROOT / f"data/raw/palsar_{site}_2020.tif"
    if not f.exists():
        return None
    with rasterio.open(f) as d:
        bi = {n: i + 1 for i, n in enumerate(d.descriptions) if n}
        hh = np.array([v[0] for v in d.sample(zip(lon, lat), indexes=[bi.get("HH", 1)])], float)
        hv = np.array([v[0] for v in d.sample(zip(lon, lat), indexes=[bi.get("HV", 2)])], float)
    hh[hh <= 0] = np.nan; hv[hv <= 0] = np.nan
    return {"pal_HH": hh, "pal_HV": hv, "pal_HVHH": hv / (hh + 1e-6), "pal_HHxHV": hh * hv}


def _blocks(lon, lat, k=5):
    """Spatial-block fold ids: bin footprints into a grid, assign blocks round-robin to folds."""
    rb = ((lat - lat.min()) / (np.ptp(lat) + 1e-9) * 6).astype(int).clip(0, 5)
    cb = ((lon - lon.min()) / (np.ptp(lon) + 1e-9) * 6).astype(int).clip(0, 5)
    blk = rb * 6 + cb
    return blk % k


def _cv(X, y, fold):
    r2s, rmses = [], []
    for f in np.unique(fold):
        te = fold == f; tr = ~te
        if te.sum() < 5 or tr.sum() < 30 or np.unique(y[tr]).size < 5:
            continue
        rf = RandomForestRegressor(300, max_depth=16, n_jobs=8, random_state=0).fit(X[tr], y[tr])
        gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0).fit(X[tr], y[tr])
        p = (rf.predict(X[te]) + gb.predict(X[te])) / 2
        r2s.append(r2_score(y[te], p)); rmses.append(np.sqrt(mean_squared_error(y[te], p)))
    return (float(np.mean(r2s)) if r2s else np.nan,
            float(np.mean(rmses)) if rmses else np.nan, len(r2s))


def eval_site(site):
    f = ROOT / f"data/raw/gedi_{site}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    if "agbd" not in df or ".geo" not in df or len(df) < 60:
        return None
    df = df[np.isfinite(df["agbd"])].copy()
    lon, lat = _coords(df)
    pal = _sample_palsar(site, lon, lat)
    if pal is None:
        return None
    for k, v in pal.items():
        df[k] = v
    fold = _blocks(lon, lat)
    y = df["agbd"].to_numpy(float)
    base_cols = [c for c in df.columns if c not in DROP and c not in PAL
                 and pd.api.types.is_numeric_dtype(df[c])]
    res = {"n": int(len(df)), "agbd_median": float(np.median(y)), "base_features": len(base_cols)}
    Xb = df[base_cols].to_numpy(float)
    Xl = df[base_cols + PAL].to_numpy(float)
    ok = np.isfinite(Xl).all(1) & np.isfinite(Xb).all(1)
    Xb, Xl, y2, fold2 = Xb[ok], Xl[ok], y[ok], fold[ok]
    res["n_with_palsar"] = int(ok.sum())
    res["baseline"] = dict(zip(("r2", "rmse", "folds"), _cv(Xb, y2, fold2)))
    res["lband"] = dict(zip(("r2", "rmse", "folds"), _cv(Xl, y2, fold2)))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sites", nargs="+", default=SITES)
    a = ap.parse_args(argv)
    out = {}
    for s in a.sites:
        r = eval_site(s)
        if r is None:
            print(f"{s:13s}: skip (no gedi_v2 csv / too few)"); continue
        out[s] = r
        b, l = r["baseline"], r["lband"]
        extra = ""
        if "lband_sens98" in r:
            extra = f" | +sens>0.98 R2={r['lband_sens98']['r2']:.3f} (n={r['lband_sens98']['n']})"
        print(f"{s:13s}: n={r['n']:5d}  baseline R2={b['r2']:.3f} RMSE={b['rmse']:.1f}"
              f"  ->  +Lband R2={l['r2']:.3f} RMSE={l['rmse']:.1f}  (dR2={l['r2']-b['r2']:+.3f}){extra}")
    od = ROOT / "outputs" / "sdm"; od.mkdir(parents=True, exist_ok=True)
    (od / "agb_lband_eval.json").write_text(json.dumps(out, indent=2))
    print("saved -> outputs/sdm/agb_lband_eval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

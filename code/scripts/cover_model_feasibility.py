"""FEASIBILITY gate for a multi-feature wall-to-wall GEDI-COVER model (review §28.2): is canopy cover
LEARNABLE from S2/S1(+PALSAR) features at these sparse mangroves, enough to beat the NDVI proxy?

No new GEE export: spatially JOIN GEDI L2B cover footprints (gedi_cover_<site>.csv) to the S2/S1 feature
footprints (gedi_<site>.csv) — same GEDI shots, matched by nearest coord (<40 m) — and sample PALSAR HH/HV
locally. Train cover ~ features (RF+GBM) under 5-fold SPATIAL-BLOCK CV; compare to a cover~NDVI-only
baseline and to the NDVI-threshold product's 0.27 class-agreement. Verdict gates the wall-to-wall build.
  python scripts/cover_model_feasibility.py
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, rasterio
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
PAL = ["pal_HH", "pal_HV"]
DROP = {"agbd", "agbd_se", "sensitivity", "rh98", "rh100", "rh98_1", "system:index", ".geo", "cover", "NDVI_cov"}
TOL = 0.0004  # ~40 m


def _coords(df):
    lon, lat = [], []
    for g in df[".geo"]:
        c = json.loads(g)["coordinates"]; lon.append(c[0]); lat.append(c[1])
    return np.array(lon), np.array(lat)


def _cls(c):
    return np.where(c < 0.10, 0, np.where(c < 0.40, 1, np.where(c < 0.70, 2, 3)))


def _pal(site, lon, lat):
    f = ROOT / f"data/raw/palsar_{site}_2020.tif"
    if not f.exists():
        return None
    with rasterio.open(f) as d:
        bi = {n: i + 1 for i, n in enumerate(d.descriptions) if n}
        hh = np.array([v[0] for v in d.sample(zip(lon, lat), indexes=[bi.get("HH", 1)])], float)
        hv = np.array([v[0] for v in d.sample(zip(lon, lat), indexes=[bi.get("HV", 2)])], float)
    hh[hh <= 0] = np.nan; hv[hv <= 0] = np.nan
    return hh, hv


def build():
    rows = []
    fcols = None
    blocks = []
    for i, s in enumerate(SITES):
        cf = ROOT / f"data/raw/gedi_cover_{s}.csv"; ff = ROOT / f"data/raw/gedi_{s}.csv"
        if not (cf.exists() and ff.exists()):
            continue
        dc = pd.read_csv(cf); dc = dc[np.isfinite(dc.cover)]
        df = pd.read_csv(ff); df = df[np.isfinite(df.agbd)]
        clon, clat = _coords(dc); flon, flat = _coords(df)
        tree = cKDTree(np.c_[flon, flat]); dist, idx = tree.query(np.c_[clon, clat], k=1)
        keep = dist < TOL
        if keep.sum() < 30:
            print(f"  {s}: only {keep.sum()} matched — skip"); continue
        feat = df.iloc[idx[keep]].reset_index(drop=True)
        cov = dc.cover.to_numpy(float)[keep]; cov = cov / 100.0 if cov.max() > 1.5 else cov
        lon, lat = clon[keep], clat[keep]
        pal = _pal(s, lon, lat)
        if pal is not None:
            feat["pal_HH"], feat["pal_HV"] = pal
        cols = [c for c in feat.columns if c not in DROP and pd.api.types.is_numeric_dtype(feat[c])]
        fcols = cols
        block = (lat * 0 + i) * 1000 + (((lat - lat.min()) / (np.ptp(lat) + 1e-9) * 4).astype(int) * 4
                                        + ((lon - lon.min()) / (np.ptp(lon) + 1e-9) * 4).astype(int))
        sub = feat[cols].copy(); sub["cover"] = cov; sub["block"] = block; sub["ndvi"] = feat.get("NDVI", np.nan)
        rows.append(sub)
        print(f"  {s:13s}: matched {keep.sum()} cover↔feature footprints (<40m)")
    D = pd.concat(rows, ignore_index=True)
    return D, fcols


def cv(X, y, fold):
    r2s, rms, pred = [], [], np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f; tr = ~te
        if te.sum() < 5 or tr.sum() < 30:
            continue
        rf = RandomForestRegressor(300, max_depth=12, n_jobs=8, random_state=0).fit(X[tr], y[tr])
        gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0).fit(X[tr], y[tr])
        p = (rf.predict(X[te]) + gb.predict(X[te])) / 2
        pred[te] = p; r2s.append(r2_score(y[te], p)); rms.append(np.sqrt(mean_squared_error(y[te], p)))
    return float(np.mean(r2s)), float(np.mean(rms)), pred


def main():
    D, fcols = build()
    y = D["cover"].to_numpy(float); fold = (D["block"].to_numpy() % 5)
    Xfull = D[fcols].to_numpy(float)
    ok = np.isfinite(Xfull).all(1)
    Xf, yf, foldf = Xfull[ok], y[ok], fold[ok]
    r2_full, rmse_full, pred_full = cv(Xf, yf, foldf)
    # NDVI-only baseline
    Xn = D["ndvi"].to_numpy(float).reshape(-1, 1); okn = np.isfinite(Xn).all(1)
    r2_ndvi, rmse_ndvi, _ = cv(Xn[okn], y[okn], fold[okn])
    # class agreement of the multi-feature model (predicted cover class vs true)
    agree = float((_cls(pred_full[np.isfinite(pred_full)]) == _cls(yf[np.isfinite(pred_full)])).mean())
    print(f"\nn={len(yf)} matched footprints; {len(fcols)} features (incl PALSAR)")
    print(f"cover ~ multi-feature  : CV R²={r2_full:.3f}  RMSE={rmse_full:.3f}  class-agreement={agree:.3f}")
    print(f"cover ~ NDVI only      : CV R²={r2_ndvi:.3f}  RMSE={rmse_ndvi:.3f}")
    print(f"(NDVI-threshold product class-agreement was 0.27, §28.2)")
    better = (agree - 0.27 >= 0.10) and (r2_full >= 0.3)
    verdict = ("LEARNABLE — multi-feature cover model clearly beats NDVI → worth building wall-to-wall"
               if better else
               "NOT worth it — cover is weakly learnable here (sparse regime); wall-to-wall would be marginal. "
               "Keep NDVI-as-weak-proxy + GEDI-cover footprint characterization")
    print("VERDICT:", verdict)
    (ROOT / "outputs/sdm/cover_model_feasibility.json").write_text(json.dumps(
        {"n": int(len(yf)), "n_features": len(fcols), "cv_r2_multifeature": round(r2_full, 3),
         "rmse_multifeature": round(rmse_full, 3), "class_agreement_model": round(agree, 3),
         "cv_r2_ndvi_only": round(r2_ndvi, 3), "ndvi_product_agreement": 0.27, "verdict": verdict}, indent=2))
    print("saved -> outputs/sdm/cover_model_feasibility.json")


if __name__ == "__main__":
    main()

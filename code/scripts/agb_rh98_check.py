#!/usr/bin/env python
"""Biomass-model check: which canopy-height variable the model trains on versus maps with.

The GEDI training table is exported as l4a.addBands(l2a).addBands(features) (download/gedi.py), so
its column `rh98` is the L2A relative height of the footprint's own shots and `rh98_1` is the
feature raster's smoothed canopy-height band (90 m focal mean, 0 where no footprint lies within
90 m; process/features.py). module2 keeps table columns whose NAMES match the raster bands, so it
trains on shot-level `rh98` but predicts with the smoothed raster band also named `rh98`.

Per site, with the production stacking ensemble and the production 5 km / 5-fold spatial-block CV
(model/agb_ensemble.train_agb_ensemble, no model cache), four feature sets are scored:
  V0 parity      production features (table rh98 = shot level)  -> must reproduce Table 3
  V1 map-basis   rh98 replaced by rh98_1 (the variable the maps actually receive)
  V2 no-height   no canopy-height predictor
  (V1-V3 early-stop the FCNN on an inner split of the training fold; V0b = V0 features that way)
  V3 fold-safe   rh98_1 for training rows; for each test footprint, the mean shot-level rh98 of
                 TRAINING-fold footprints within 90 m (0 if none), i.e. the value a map pixel gets
                 when its own shot is not in the layer. Approximate: the production layer also
                 used L2A shots that are not in this table.
Also reports, from the published AGB rasters, mean mapped AGB within 90 m of a training footprint
versus more than 500 m from any, which shows whether mapped biomass collapses away from GEDI tracks.

Writes outputs/sdm/agb_rh98_check.json only. Reads data/raw/gedi_<site>.csv, data/manifest.json and
outputs/carbon/agb_<site>_<year>.tif; overwrites nothing.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove.process.gee_csv import load_gee_table            # noqa: E402
from mangrove.model.agb_ensemble import train_agb_ensemble      # noqa: E402

SITES = ["sundarbans", "coringa", "bhitarkanika", "muthupet", "krishna", "kachchh"]
TABLE3 = {"sundarbans": 0.89, "coringa": 0.95, "bhitarkanika": 0.89, "muthupet": 0.87,
          "krishna": 0.28, "kachchh": 0.94}
NON_FEATURE = {"class", "agbd", "agbd_se", "lon", "lat", "system:index"}
MAP_YEAR = 2021
R_KM = 0.09


def raster_bands(manifest, site):
    for y in range(2017, 2026):
        b = (manifest.get(f"export.features_s2.{site}.{y}") or {}).get("meta", {}).get("bands")
        if b:
            return list(b)
    raise SystemExit(f"no features_s2 band list in manifest for {site}")


def km_xy(lon, lat, lat0):
    return lon * 111.320 * np.cos(np.radians(lat0)), lat * 110.574


def fold_safe_rh98(df, folds, lat0):
    """Test rows: mean shot-level rh98 of training-fold footprints within 90 m, else 0."""
    x, y = km_xy(df["lon"].to_numpy(), df["lat"].to_numpy(), lat0)
    shot = df["rh98"].to_numpy(float)
    out = df["rh98_1"].to_numpy(float).copy()
    per_fold = {}
    for fi, (tr, te) in enumerate(folds):
        vals = np.empty(len(te))
        for j, i in enumerate(te):
            d2 = (x[tr] - x[i]) ** 2 + (y[tr] - y[i]) ** 2
            near = d2 <= R_KM ** 2
            vals[j] = shot[tr][near].mean() if near.any() else 0.0
        per_fold[fi] = vals
    return out, per_fold


def cv_loop(df, feats, override=None, inner_es=False):
    """Production spatial-block CV (5 km, 5 folds, RF/XGB/FCNN -> Ridge on OOF), reimplemented so the
    test rows can take per-fold values (V3) and the FCNN can early-stop on an inner split of the
    TRAINING fold instead of on the test fold (production passes the test fold as its validation set)."""
    from mangrove.model.spatial_cv import assign_blocks, block_folds
    import mangrove.model.agb_ensemble as E
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    X = df[feats].to_numpy(float); y = df["agbd"].to_numpy(float)
    folds = list(block_folds(assign_blocks(df["lon"].to_numpy(float), df["lat"].to_numpy(float), 5.0), 5))
    oof = {k: np.full(len(y), np.nan) for k in ("rf", "xgb", "fcnn")}
    for fi, (tr, te) in enumerate(folds):
        Xte = X[te].copy()
        if override is not None:
            Xte[:, feats.index(override[0])] = override[1][fi]
        rf = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=42).fit(X[tr], y[tr])
        xg = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
                          n_jobs=-1, random_state=42).fit(X[tr], y[tr])
        nn = E._FCNN(in_dim=X.shape[1])
        if inner_es:
            r = np.random.default_rng(42).permutation(len(tr)); k = max(1, len(tr) // 5)
            iv, it = tr[r[:k]], tr[r[k:]]
            nn.fit(X[it], y[it], X[iv], y[iv])
        else:
            nn.fit(X[tr], y[tr], Xte, y[te])
        oof["rf"][te] = rf.predict(Xte); oof["xgb"][te] = xg.predict(Xte); oof["fcnn"][te] = nn.predict(Xte)
    Z = np.column_stack([oof[k] for k in ("rf", "xgb", "fcnn")])
    meta = Ridge(alpha=1.0).fit(Z, y)
    return E._metrics(y, meta.predict(Z)), folds


def map_near_far(site, df):
    import rasterio
    p = ROOT / "outputs" / "carbon" / f"agb_{site}_{MAP_YEAR}.tif"
    if not p.exists():
        return {"note": f"{p.name} not present"}
    with rasterio.open(p) as r:
        a = r.read(1).astype(float); nod = r.nodata; T = r.transform
        if nod is not None:
            a[a == nod] = np.nan
        rows, cols = np.nonzero(np.isfinite(a))
        if rows.size == 0:
            return {"note": "empty raster"}
        rng = np.random.default_rng(42)
        k = rng.choice(rows.size, size=min(200000, rows.size), replace=False)
        rows, cols = rows[k], cols[k]
        xs, ys = rasterio.transform.xy(T, rows, cols)
    xs = np.asarray(xs); ys = np.asarray(ys)
    lat0 = float(np.nanmean(df["lat"]))
    px, py = km_xy(xs, ys, lat0); fx, fy = km_xy(df["lon"].to_numpy(), df["lat"].to_numpy(), lat0)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.c_[fx, fy]).query(np.c_[px, py])
    v = a[rows, cols]
    near, far = v[d <= R_KM], v[d > 0.5]
    return {"year": MAP_YEAR, "n_sampled_px": int(v.size),
            "share_px_within_90m_of_footprint": round(float((d <= R_KM).mean()), 4),
            "mean_agb_within_90m": round(float(np.nanmean(near)), 2) if near.size else None,
            "mean_agb_beyond_500m": round(float(np.nanmean(far)), 2) if far.size else None,
            "gedi_footprint_mean_agbd": round(float(df["agbd"].mean()), 2)}


def main():
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    out = {"note": __doc__.split("\n\n")[0], "sites": {}}
    for s in SITES:
        t0 = time.time()
        df = load_gee_table(ROOT / "data" / "raw" / f"gedi_{s}.csv")
        bands = raster_bands(manifest, s)
        base = [c for c in df.columns if c not in NON_FEATURE and df[c].dtype != object and c in bands]
        assert "rh98" in base and "rh98_1" not in base, (s, "production feature set not as expected")
        res = {"n": int(len(df)), "n_features_production": len(base),
               "corr_agbd_rh98_shot": round(float(np.corrcoef(df.agbd, df.rh98)[0, 1]), 3),
               "corr_agbd_rh98_smoothed": round(float(np.corrcoef(df.agbd, df.rh98_1)[0, 1]), 3)}
        v0 = train_agb_ensemble(df, base, cfg={"agb_rf_trees": 500}, model_path=None, block_km=5.0, n_folds=5)
        res["V0_parity"] = v0.cv_metrics["stack"]
        res["V0_matches_table3"] = abs(v0.cv_metrics["stack"]["r2"] - TABLE3[s]) <= 0.015
        res["V0_loop"], folds = cv_loop(df, base)                    # must equal V0 (validates the loop)
        res["V0_loop_matches_production"] = abs(res["V0_loop"]["r2"] - res["V0_parity"]["r2"]) <= 0.005
        res["V0b_inner_es"], _ = cv_loop(df, base, inner_es=True)     # production features, no test-fold ES
        f1 = [c if c != "rh98" else "rh98_1" for c in base]
        res["V1_map_basis"], _ = cv_loop(df, f1, inner_es=True)
        f2 = [c for c in base if c != "rh98"]
        res["V2_no_height"], _ = cv_loop(df, f2, inner_es=True)
        dff = df.copy(); dff["rh98_fs"], per_fold = fold_safe_rh98(df, folds, float(df["lat"].mean()))
        f3 = [c if c != "rh98" else "rh98_fs" for c in base]
        res["V3_fold_safe"], _ = cv_loop(dff, f3, override=("rh98_fs", per_fold), inner_es=True)
        res["V3_share_test_with_no_training_footprint_within_90m"] = round(
            float(np.mean(np.concatenate([v == 0 for v in per_fold.values()]))), 3)
        res["map_near_far"] = map_near_far(s, df)
        res["seconds"] = round(time.time() - t0, 1)
        out["sites"][s] = res
        print(s, json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                                    for kk, vv in v.items()})
                             for k, v in res.items()}), flush=True)
    p = ROOT / "outputs" / "sdm" / "agb_rh98_check.json"
    p.write_text(json.dumps(out, indent=2)); print("saved ->", p)


if __name__ == "__main__":
    main()

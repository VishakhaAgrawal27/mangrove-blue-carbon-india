#!/usr/bin/env python
"""Biomass re-map with a canopy-height predictor that is the same in training and mapping (P39 B1/B2, F-064).

Published maps (module2): the model trained on the GEDI table column `rh98`, which is the L2A height of each
footprint's own shots, but mapped with the feature raster's `rh98` band, a 90 m focal mean that is 0 wherever
no footprint lies within 90 m (download/gedi.py stacks l4a, l2a, features, so the raster band appears in the
table as `rh98_1`). This script, for the latest map year (2025, the year every downstream stock and
carbon-at-risk script reads):

  --parity   retrain the PUBLISHED model (runners/module2 feature set, model/agb_ensemble.train_agb_ensemble)
             and re-predict 2025, reporting agreement with outputs/carbon/agb_<site>_2025.tif.
  Exact reproduction is not possible: the environment was rebuilt on 2026-09-11 after the scratch purge with
  newer scikit-learn / XGBoost / PyTorch (requirements.txt sets only minimum versions), and training is
  otherwise deterministic (two runs identical; thread count moves predictions by 5e-4 Mg/ha). So every site
  first passes a GATE: the published method re-run now must match Table 3's CV R2 within 0.01 and the
  published mean AGB within 5 %. The method change is then measured against that same-environment re-run
  (written as agb_v3base_<site>_2025.tif), so library drift is not attributed to the fix.
  default    two stacking ensembles with the production algorithm, except that the FCNN early-stops on an
             inner 20 % of the training data rather than on the test fold:
               height model  trained on the smoothed layer (table rh98_1), i.e. the variable the map supplies;
               no-height     trained without canopy height.
             A pixel is predicted by the height model where the raster rh98 > 0 (a footprint within 90 m) and
             by the no-height model elsewhere. Carbon is then built exactly as module2 does
             (analysis.carbon.carbon_components, IPCC 0.47, site root-to-shoot, Maxwell SOC).

Inputs: data/raw/gedi_<site>.csv; feat_s2_<site>_2025.tif streamed from gdrive:mangrove-project/ (deleted after
use unless --keep); outputs/extent/extent_<site>_2025.tif; the Maxwell SOC raster.
Outputs (new files): outputs/carbon/agb_v3_<site>_2025.tif (AGB, spread), carbon_total_v3_<site>_2025.tif,
agb_v3base_<site>_2025.tif and carbon_total_v3base_<site>_2025.tif (published method, current environment),
outputs/sdm/agb_remap_v3.json (parity mode: outputs/sdm/agb_remap_v3_parity.json). Nothing published is touched.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove.config import load_config                                      # noqa: E402
from mangrove import artifacts as A                                           # noqa: E402
from mangrove.process.gee_csv import load_gee_table                           # noqa: E402
from mangrove.process.raster import read_geotiff, write_geotiff, resample_to_grid   # noqa: E402
from mangrove.process import inference as INF                                  # noqa: E402
from mangrove.analysis.carbon import carbon_components                        # noqa: E402
import mangrove.model.agb_ensemble as E                                        # noqa: E402
from mangrove.model.spatial_cv import assign_blocks, block_folds               # noqa: E402

SITES = ["muthupet", "krishna", "coringa", "bhitarkanika", "kachchh", "sundarbans"]
YEAR = 2025
TABLE3_R2 = {"sundarbans": 0.89, "coringa": 0.95, "bhitarkanika": 0.89, "muthupet": 0.87, "krishna": 0.28,
             "kachchh": 0.94}
NON_FEATURE = {"class", "agbd", "agbd_se", "lon", "lat", "system:index"}


def raster_bands(manifest, site):
    b = (manifest.get(f"export.features_s2.{site}.{YEAR}") or {}).get("meta", {}).get("bands")
    if not b:
        raise SystemExit(f"no band list for features_s2.{site}.{YEAR} in the manifest")
    return list(b)


def train_stack_inner_es(df, feats, cfg_model):
    """The production stacking algorithm (RF 500 / XGB 500 / FCNN -> Ridge on out-of-fold predictions,
    5 km x 5-fold spatial blocks), with the FCNN early-stopping on an inner 20 % of its training data."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    X = df[feats].to_numpy(float); y = df["agbd"].to_numpy(float)
    lon = df["lon"].to_numpy(float); lat = df["lat"].to_numpy(float)
    good = ~np.isnan(y) & np.all(np.isfinite(np.nan_to_num(X)), axis=1)
    se = df["agbd_se"].to_numpy(float)[good] if "agbd_se" in df else np.array([])
    ref_se = float(np.sqrt(np.nanmean(np.square(se)))) if np.isfinite(se).any() else 0.0
    X, y, lon, lat = X[good], y[good], lon[good], lat[good]
    folds = list(block_folds(assign_blocks(lon, lat, cfg_model["spatial_block_km"]), cfg_model["cv_folds"]))

    def models():
        return (RandomForestRegressor(n_estimators=cfg_model.get("agb_rf_trees", 500), n_jobs=-1, random_state=42),
                XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, n_jobs=-1,
                             random_state=42),
                E._FCNN(in_dim=X.shape[1]))

    def fit_fcnn(nn, idx):
        r = np.random.default_rng(42).permutation(len(idx)); k = max(1, len(idx) // 5)
        nn.fit(X[idx[r[k:]]], y[idx[r[k:]]], X[idx[r[:k]]], y[idx[r[:k]]])

    oof = {k: np.full(len(y), np.nan) for k in ("rf", "xgb", "fcnn")}
    for tr, te in folds:
        rf, xg, nn = models()
        rf.fit(X[tr], y[tr]); xg.fit(X[tr], y[tr]); fit_fcnn(nn, tr)
        oof["rf"][te] = rf.predict(X[te]); oof["xgb"][te] = xg.predict(X[te]); oof["fcnn"][te] = nn.predict(X[te])
    Z = np.column_stack([oof[k] for k in ("rf", "xgb", "fcnn")])
    meta = Ridge(alpha=1.0).fit(Z, y)
    cv = {k: E._metrics(y, oof[k]) for k in oof}; cv["stack"] = E._metrics(y, meta.predict(Z))
    rf, xg, nn = models()
    rf.fit(X, y); xg.fit(X, y); fit_fcnn(nn, np.arange(len(y)))
    return E.EnsembleResult(meta=meta, base={"rf": rf, "xgb": xg, "fcnn": nn}, feature_names=list(feats),
                            cv_metrics=cv, ref_se=ref_se)


_DRIVE = None


def fetch(site, keep):
    """Pull the 2025 feature stack through the project's own ensure_local (process/raster.py), which
    reassembles Earth Engine shards (<stem>-NNNNNNNNNN-NNNNNNNNNN.tif: Kachchh 8, Sundarbans 6) and refuses a
    pull without disk headroom. A plain single-file copy fails on the sharded sites."""
    global _DRIVE
    from mangrove.process.raster import ensure_local
    if _DRIVE is None:
        from mangrove.pipeline import make_context
        _DRIVE = make_context().drive
    p = Path(A.local("feat_s2", load_config(), site=site, year=YEAR))
    fetched = not p.exists()
    if fetched:
        ensure_local(_DRIVE, A.remote_rel("feat_s2", site=site, year=YEAR), p)
    if not p.exists():
        raise SystemExit(f"{site}: feature stack not available after fetch")
    return p, (fetched and not keep)


def predict(feat_path, band_names, mask, models):
    """Windowed prediction over mangrove pixels only. models: list of (EnsembleResult, feats, selector) where
    selector(block_bands) -> boolean (n,) choosing the pixels that model serves."""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(feat_path) as src:
        C, H, W = src.count, src.height, src.width; prof = src.profile
        if (H, W) != mask.shape:
            raise SystemExit(f"feature raster {H}x{W} and extent {mask.shape} differ")
        agb = np.full((H, W), np.nan, np.float32); spr = np.full((H, W), np.nan, np.float32)
        used = np.zeros((H, W), np.int8)
        rows = max(64, min(H, int(1.5e9 / max(1, W * C * 4))))
        for r0 in range(0, H, rows):
            bh = min(rows, H - r0)
            blk = src.read(window=Window(0, r0, W, bh)).astype(np.float32).reshape(C, -1).T   # (n, C)
            m = (mask[r0:r0 + bh].ravel() == 1) & np.all(np.isfinite(blk), axis=1)
            a = np.full(len(m), np.nan, np.float32); s = np.full(len(m), np.nan, np.float32); u = np.zeros(len(m), np.int8)
            for mi, (res, feats, selector) in enumerate(models, start=1):
                idx = [band_names.index(f) for f in feats]
                sel = m & selector(blk, band_names)
                if sel.any():
                    mu, sd = E.predict_agb(res, blk[sel][:, idx])
                    a[sel] = np.clip(mu, 0.0, INF.AGB_MAX_MG_HA); s[sel] = np.clip(sd, 0.0, INF.AGB_MAX_MG_HA)
                    u[sel] = mi
            agb[r0:r0 + bh] = a.reshape(bh, W); spr[r0:r0 + bh] = s.reshape(bh, W); used[r0:r0 + bh] = u.reshape(bh, W)
    return agb, spr, used, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(SITES)); ap.add_argument("--parity", action="store_true")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); manifest = json.loads((ROOT / "data/manifest.json").read_text())
    cfg_model = cfg.raw["model"]
    soc_files = (manifest.get("download.maxwell_soc") or {}).get("meta", {}).get("files", [])
    soc_global = Path(soc_files[0]) if soc_files else None
    soc_fetched = False
    if not a.parity:                               # carbon needs the SOC product; parity does not
        if soc_global is None:
            raise SystemExit("no SOC product recorded in the manifest -- refusing to build carbon without it")
        if not soc_global.exists():
            soc_global.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rclone", "copyto", f"gdrive:mangrove-project/soc/{soc_global.name}", str(soc_global)],
                           check=True)
            soc_fetched = True
        if not soc_global.exists():
            raise SystemExit(f"SOC product missing after fetch: {soc_global}")
    out_p = ROOT / ("outputs/sdm/agb_remap_v3_parity.json" if a.parity else "outputs/sdm/agb_remap_v3.json")
    out = json.loads(out_p.read_text()) if out_p.exists() else {"doc": __doc__.split("\n\n")[0], "sites": {}}
    for site in a.sites.split(","):
        prev = out["sites"].get(site)
        if (not a.parity and prev and prev.get("gate_published_method_now", {}).get("pass")
                and (ROOT / f"outputs/carbon/agb_v3_{site}_{YEAR}.tif").exists()
                and (ROOT / f"outputs/carbon/carbon_total_v3base_{site}_{YEAR}.tif").exists()):
            print(site, "already done -- skipped", flush=True); continue
        t0 = time.time(); S = cfg.site(site)
        df = load_gee_table(ROOT / f"data/raw/gedi_{site}.csv")
        bands = raster_bands(manifest, site)
        prod = [c for c in df.columns if c not in NON_FEATURE and df[c].dtype != object and c in bands]
        assert "rh98" in prod and "rh98_1" not in prod, (site, "feature set not as published")
        mask = read_geotiff(ROOT / f"outputs/extent/extent_{site}_{YEAR}.tif")[0][0]
        feat_path, evict = fetch(site, a.keep)
        rec = {"n_footprints": int(len(df))}
        if a.parity:
            res = E.train_agb_ensemble(df, prod, cfg=cfg_model, model_path=None,
                                       block_km=cfg_model["spatial_block_km"], n_folds=cfg_model["cv_folds"])
            agb, spr, used, prof = predict(feat_path, bands, mask, [(res, prod, lambda b, n: np.ones(len(b), bool))])
            with __import__("rasterio").open(ROOT / f"outputs/carbon/agb_{site}_{YEAR}.tif") as r:
                pub = r.read(1)
            ok = np.isfinite(pub) & np.isfinite(agb)
            d = np.abs(agb[ok] - pub[ok])
            rec.update({"cv_stack": res.cv_metrics["stack"], "px": int(ok.sum()),
                        "mean_abs_diff": round(float(d.mean()), 5), "p999_abs_diff": round(float(np.percentile(d, 99.9)), 4),
                        "max_abs_diff": round(float(d.max()), 4), "mean_published": round(float(pub[ok].mean()), 3),
                        "mean_reproduced": round(float(agb[ok].mean()), 3),
                        "finite_mask_equal": bool(np.array_equal(np.isfinite(pub), np.isfinite(agb)))})
            rec["parity"] = "PASS" if (rec["mean_abs_diff"] < 0.01 and rec["finite_mask_equal"]) else "FAIL"
        else:
            import rasterio, sklearn, xgboost, torch
            rec["environment"] = {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                                  "torch": torch.__version__, "numpy": np.__version__}
            base = E.train_agb_ensemble(df, prod, cfg=cfg_model, model_path=None,
                                        block_km=cfg_model["spatial_block_km"], n_folds=cfg_model["cv_folds"])
            agb0, spr0, _, prof = predict(feat_path, bands, mask, [(base, prod, lambda b, n: np.ones(len(b), bool))])
            with rasterio.open(ROOT / f"outputs/carbon/agb_{site}_{YEAR}.tif") as r:
                pub = r.read(1)
            ok = np.isfinite(pub) & np.isfinite(agb0)
            gate = {"cv_r2_now": round(base.cv_metrics["stack"]["r2"], 4), "cv_r2_table3": TABLE3_R2[site],
                    "mean_published": round(float(pub[ok].mean()), 4), "mean_now": round(float(agb0[ok].mean()), 4),
                    "mean_abs_diff": round(float(np.abs(agb0[ok] - pub[ok]).mean()), 4),
                    "finite_mask_equal": bool(np.array_equal(np.isfinite(pub), np.isfinite(agb0)))}
            gate["mean_rel_diff"] = round((gate["mean_now"] - gate["mean_published"]) / gate["mean_published"], 4)
            gate["pass"] = (abs(gate["cv_r2_now"] - gate["cv_r2_table3"]) <= 0.01 and abs(gate["mean_rel_diff"]) <= 0.05
                            and gate["finite_mask_equal"])
            rec["gate_published_method_now"] = gate
            if not gate["pass"]:
                out["sites"][site] = rec; out_p.write_text(json.dumps(out, indent=2))
                raise SystemExit(f"{site}: published method does not reproduce within the gate {gate} -- stopping")
            dfh = df.copy(); dfh["rh98"] = df["rh98_1"]              # the smoothed layer, as the map supplies it
            noh = [f for f in prod if f != "rh98"]
            mh = train_stack_inner_es(dfh, prod, cfg_model)
            mn = train_stack_inner_es(df, noh, cfg_model)
            ih = bands.index("rh98")
            agb, spr, used, prof = predict(feat_path, bands, mask, [
                (mh, prod, lambda b, n: b[:, ih] > 0), (mn, noh, lambda b, n: ~(b[:, ih] > 0))])
            soc = resample_to_grid(soc_global, prof)[0]
            soc = np.clip(np.nan_to_num(soc, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
            cf = cfg.raw["carbon"]["carbon_fraction"]
            comp = carbon_components(agb, soc, root_to_shoot=S.root_to_shoot, carbon_fraction=cf, pools=cfg.carbon_pools)
            comp0 = carbon_components(agb0, soc, root_to_shoot=S.root_to_shoot, carbon_fraction=cf, pools=cfg.carbon_pools)
            write_geotiff(ROOT / f"outputs/carbon/agb_v3_{site}_{YEAR}.tif", np.stack([agb, spr]), prof)
            write_geotiff(ROOT / f"outputs/carbon/carbon_total_v3_{site}_{YEAR}.tif", comp["c_total"], prof)
            write_geotiff(ROOT / f"outputs/carbon/agb_v3base_{site}_{YEAR}.tif", np.stack([agb0, spr0]), prof)
            write_geotiff(ROOT / f"outputs/carbon/carbon_total_v3base_{site}_{YEAR}.tif", comp0["c_total"], prof)
            rec["mean_agb_published_method_now"] = round(float(np.nanmean(agb0)), 3)
            mm = np.isfinite(agb)
            rec.update({"cv_height_model": mh.cv_metrics["stack"], "cv_no_height_model": mn.cv_metrics["stack"],
                        "mangrove_px": int(mm.sum()),
                        "share_px_height_model": round(float((used == 1).sum() / max(1, mm.sum())), 4),
                        "mean_agb_height_px": round(float(np.nanmean(agb[used == 1])), 3) if (used == 1).any() else None,
                        "mean_agb_no_height_px": round(float(np.nanmean(agb[used == 2])), 3) if (used == 2).any() else None,
                        "mean_agb_all": round(float(np.nanmean(agb)), 3)})
        rec["seconds"] = round(time.time() - t0, 1)
        if evict:
            feat_path.unlink()                         # stream-and-evict: the feature stack is re-derivable from Drive
        out["sites"][site] = rec; out_p.write_text(json.dumps(out, indent=2))
        print(site, json.dumps(rec), flush=True)
        if a.parity and rec["parity"] != "PASS":
            raise SystemExit(f"{site}: parity FAILED -- not proceeding")
    if soc_fetched and not a.keep:
        soc_global.unlink()                            # stream-and-evict
    print("saved ->", out_p)


if __name__ == "__main__":
    main()

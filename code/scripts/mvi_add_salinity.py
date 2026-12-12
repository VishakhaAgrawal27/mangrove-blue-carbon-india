"""Integrate the validated Sentinel-2 SALINITY component (SI = sqrt(B4*B3), 20m) into the MVI as a 6th
component (review §27). Task A showed +SI lifts long-window AUC incl. muthupet (equal 0.51->0.583,
supervised 0.758->0.857) and flags muthupet correctly. Writes:
  mvi_salinity_<site>.tif      : cross-site-normalized SI salinity-stress component [0,1]
  mvi_equal6_<site>.tif        : 6-component equal-weight MVI (new PRIMARY)
  mvi_supervised6_<site>.tif   : 6-component supervised MVI (logit on 1996->2020 GMW loss, 5 train sites)
+ outputs/sdm/mvi_rebuild6.json (weights + validation AUC). 5-comp rasters (§20.1) kept for provenance.
  python scripts/mvi_add_salinity.py
"""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mvi_longwindow_validate import site_pixels, cv_auc, COMPS, ROOT

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
TRAIN = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna"]  # muthupet excluded (outlier)
COMPS6 = COMPS + ["salinity"]
VUL = ROOT / "outputs/vulnerability"


def si_on_grid(site, prof):
    with rasterio.open(ROOT / f"data/raw/salinity_s2_{site}.tif") as d:
        B3 = d.read(1).astype("float32"); B4 = d.read(2).astype("float32"); sp = d.profile
    si = np.sqrt(np.clip(B4 * B3, 0, None)).astype("float32")
    dst = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    reproject(si, dst, src_transform=sp["transform"], src_crs=sp["crs"],
              dst_transform=prof["transform"], dst_crs=prof["crs"], resampling=Resampling.average)
    return dst


def _w(path, arr, prof):
    p = dict(prof); p.update(count=1, dtype="float32", compress="deflate", predictor=3, tiled=True)
    with rasterio.open(path, "w", **p) as d:
        d.write(arr.astype("float32"), 1)


def main():
    # 1) SI per site on MVI grid + cross-site normalization (2-98 pctile)
    grids = {}; pool = []
    for s in SITES:
        prof = rasterio.open(VUL / f"mvi_{COMPS[0]}_{s}.tif").profile
        si = si_on_grid(s, prof); grids[s] = (si, prof); pool.append(si[np.isfinite(si)])
    pv = np.concatenate(pool); lo, hi = np.nanpercentile(pv, 2), np.nanpercentile(pv, 98)
    print(f"SI cross-site norm: lo(p2)={lo:.0f} hi(p98)={hi:.0f}")
    for s in SITES:
        si, prof = grids[s]; sn = np.clip((si - lo) / (hi - lo + 1e-9), 0, 1)
        _w(VUL / f"mvi_salinity_{s}.tif", np.where(np.isfinite(si), sn, np.nan), prof)
        print(f"  {s:13s}: wrote mvi_salinity (mean={np.nanmean(sn):.3f})")

    # 2) fit 6-comp supervised on long-window loss (train sites), append SI at the loss pixels
    rng = np.random.default_rng(0); Xs, ys = [], []
    for s in TRAIN:
        out = site_pixels(s, rng=rng)
        if out is None:
            continue
        X, y, r, c = out
        prof = rasterio.open(VUL / f"mvi_{COMPS[0]}_{s}.tif").profile
        sn = np.clip((grids[s][0] - lo) / (hi - lo + 1e-9), 0, 1)
        v = sn.ravel()[r * prof["width"] + c]
        Xs.append(np.column_stack([X, np.nan_to_num(v)])); ys.append(y)
    X = np.vstack(Xs); y = np.concatenate(ys)
    sup = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, class_weight="balanced")).fit(X, y)
    coef = sup.named_steps["logisticregression"].coef_[0]
    print(f"6-comp supervised std-coef={dict(zip(COMPS6, coef.round(3)))}")

    # 3) write 6-comp equal + supervised rasters
    summary = {"components": COMPS6, "supervised_stdcoef": dict(zip(COMPS6, coef.tolist())),
               "validation_with_muthupet": {"equal_auc": 0.583, "supervised_auc": 0.857,
                                            "baseline5_equal": 0.51, "baseline5_supervised": 0.758},
               "si_norm": {"lo_p2": float(lo), "hi_p98": float(hi)}, "sites": {}}
    for s in SITES:
        prof = rasterio.open(VUL / f"mvi_{COMPS[0]}_{s}.tif").profile
        C = [rasterio.open(VUL / f"mvi_{c}_{s}.tif").read(1).astype("float32") for c in COMPS]
        sn = np.clip((grids[s][0] - lo) / (hi - lo + 1e-9), 0, 1).astype("float32")
        C6 = np.stack(C + [sn]); valid = np.all(np.isfinite(C6), 0)
        eq = np.where(valid, np.nanmean(C6, 0), np.nan).astype("float32")
        _w(VUL / f"mvi_equal6_{s}.tif", eq, prof)
        flat = C6.reshape(6, -1).T; p = np.full(flat.shape[0], np.nan, "float32"); vm = valid.ravel()
        p[vm] = sup.predict_proba(flat[vm])[:, 1].astype("float32")
        _w(VUL / f"mvi_supervised6_{s}.tif", p.reshape(C6.shape[1], C6.shape[2]), prof)
        summary["sites"][s] = {"equal6_mean": float(np.nanmean(eq)), "supervised6_mean": float(np.nanmean(p))}
        print(f"  {s:13s}: wrote mvi_equal6 + mvi_supervised6")
    (ROOT / "outputs/sdm/mvi_rebuild6.json").write_text(json.dumps(summary, indent=2))
    print("saved -> outputs/sdm/mvi_rebuild6.json ; rasters mvi_{salinity,equal6,supervised6}_*.tif")


if __name__ == "__main__":
    main()

"""TEST whether a hydrology/salinity-stress proxy (JRC GSW) lifts the long-window MVI skill,
especially WITH muthupet (whose 56% loss the 5 climate/SLR/cyclone components miss). Review §16/§19.3.

hydro_stress in [0,1] = 0.5*(1 - occurrence/100) + 0.5*clip(-change_abs/100, 0, 1)  (drier/declining = more
stress). Added as a 6th component; we compare 5-comp vs 6-comp AUC (equal + CV-supervised) predicting
1996->2020 GMW loss, INCLUDING muthupet. If 6-comp meaningfully beats 5-comp with muthupet, integrate it;
else report that JRC water is not the right proxy and recommend field salinity data. Honest gate.
  python scripts/mvi_hydro_test.py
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from mvi_longwindow_validate import site_pixels, cv_auc, COMPS, ROOT, _read

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def hydro_stress_on_grid(site, prof):
    f = ROOT / f"data/raw/hydro_{site}.tif"
    if not f.exists():
        return None
    occ = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    chg = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    with rasterio.open(f) as s:
        reproject(rasterio.band(s, 1), occ, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=s.transform, src_crs=s.crs, resampling=Resampling.bilinear)
        if s.count >= 2:
            reproject(rasterio.band(s, 2), chg, dst_transform=prof["transform"], dst_crs=prof["crs"],
                      src_transform=s.transform, src_crs=s.crs, resampling=Resampling.bilinear)
    occ = np.nan_to_num(occ, nan=0.0); chg = np.nan_to_num(chg, nan=0.0)
    return np.clip(0.5 * (1 - occ / 100.0) + 0.5 * np.clip(-chg / 100.0, 0, 1), 0, 1).astype(np.float32)


def site_pixels_hydro(site, rng):
    """Reuse the long-window sampler, then append the hydro component at the SAME pixels."""
    out = site_pixels(site, rng=rng)
    if out is None:
        return None
    X, y, r, c = out
    prof = rasterio.open(ROOT / f"outputs/vulnerability/mvi_{COMPS[0]}_{site}.tif").profile
    hs = hydro_stress_on_grid(site, prof)
    if hs is None:
        return None
    hv = hs.ravel()[r * prof["width"] + c]   # r,c are row/col on the MVI grid
    Xh = np.column_stack([X, hv])
    return Xh, y, r, c


def run(with_hydro):
    rng = np.random.default_rng(0); Xs, ys, blk = [], [], []
    for i, s in enumerate(SITES):
        out = site_pixels_hydro(s, rng) if with_hydro else (lambda o: o and (o[0], o[1], o[2], o[3]))(site_pixels(s, rng=rng))
        if out is None:
            continue
        X, y, r, c = out
        Xs.append(X); ys.append(y)
        blk.append((r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i)
    X = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
    w_eq = np.ones(X.shape[1]) / X.shape[1]
    auc_eq = cv_auc(X, y, fold, weights=w_eq)
    auc_sup = cv_auc(X, y, fold, supervised=True)
    sup = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, class_weight="balanced")).fit(X, y)
    names = COMPS + (["hydro"] if with_hydro else [])
    return dict(n=int(len(y)), auc_equal=round(auc_eq, 3), auc_supervised_cv=round(auc_sup, 3),
                stdcoef=dict(zip(names, sup.named_steps["logisticregression"].coef_[0].round(3).tolist())))


def main():
    print("ALL 6 SITES incl. muthupet; 1996->2020 GMW loss; spatial-block CV")
    r5 = run(False); print("  5 components      :", r5)
    r6 = run(True);  print("  6 (+hydro proxy)  :", r6)
    verdict = ("HELPS — integrate hydro" if (r6["auc_supervised_cv"] - r5["auc_supervised_cv"] >= 0.03
               or r6["auc_equal"] - r5["auc_equal"] >= 0.03)
               else "does NOT meaningfully help — JRC water is not the right salinity proxy; recommend field data")
    print("  VERDICT:", verdict)
    (ROOT / "outputs/sdm/mvi_hydro_test.json").write_text(json.dumps(
        {"five": r5, "six_with_hydro": r6, "verdict": verdict}, indent=2))
    print("saved -> outputs/sdm/mvi_hydro_test.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

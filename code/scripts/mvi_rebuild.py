"""O3 production rebuild — replace entropy MVI with the LONG-WINDOW-VALIDATED weighting (review §19.3).

Long-window (1996->2020 GMW) validation showed entropy has weak skill; EQUAL weighting and a
CV-supervised logit both reach AUC~0.71 on the 5 SLR/climate/cyclone-gradient sites. This rebuilds
the per-site MVI raster two ways:
  mvi_equal_<site>.tif      = mean of the 5 already-[0,1] components (transparent PRIMARY; AUC 0.71)
  mvi_supervised_<site>.tif = P(loss) from a logit trained on observed 1996->2020 GMW loss (5 sites,
                              standardized components), applied per pixel (reported comparison, §18)
Entropy rasters (mvi_<site>.tif) are LEFT IN PLACE (not overwritten) for provenance.
Supervised model trained on the validated 5-site set (muthupet excluded — outlier, §19.3); applied to
all sites (muthupet supervised = extrapolation, flagged).

  python scripts/mvi_rebuild.py
"""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import numpy as np, rasterio
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mvi_longwindow_validate import site_pixels, COMPS

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
TRAIN_SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna"]  # muthupet excluded (§19.3)


def _w(path, arr, prof):
    p = dict(prof); p.update(count=1, dtype="float32", compress="deflate", predictor=3, tiled=True)
    with rasterio.open(path, "w", **p) as d:
        d.write(arr.astype("float32"), 1)


def main():
    out = ROOT / "outputs" / "vulnerability"
    # 1) fit supervised logit on pooled long-window loss (5 validated sites)
    rng = np.random.default_rng(0); Xs, ys = [], []
    for s in TRAIN_SITES:
        r = site_pixels(s, rng=rng)
        if r:
            Xs.append(r[0]); ys.append(r[1])
    X = np.vstack(Xs); y = np.concatenate(ys)
    sup = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=400, class_weight="balanced")).fit(X, y)
    coef = sup.named_steps["logisticregression"].coef_[0]
    print(f"supervised trained on {len(y)} px (5 sites); std-coef={dict(zip(COMPS, coef.round(3)))}")

    summary = {"weights": {"equal": [0.2] * 5, "supervised_stdcoef": dict(zip(COMPS, coef.tolist()))},
               "train_sites": TRAIN_SITES, "sites": {}}
    for s in SITES:
        comps = [out / f"mvi_{c}_{s}.tif" for c in COMPS]
        if not all(f.exists() for f in comps):
            print(f"  {s}: skip (missing components)"); continue
        with rasterio.open(comps[0]) as d:
            prof = d.profile
        C = np.stack([rasterio.open(f).read(1).astype("float32") for f in comps])  # (5,H,W) in [0,1]
        valid = np.all(np.isfinite(C), 0)
        H, Wd = C.shape[1], C.shape[2]
        # equal-weight MVI
        eq = np.where(valid, np.nanmean(C, 0), np.nan).astype("float32")
        _w(out / f"mvi_equal_{s}.tif", eq, prof)
        # supervised MVI = P(loss)
        flat = C.reshape(5, -1).T
        p = np.full(flat.shape[0], np.nan, "float32")
        vm = valid.ravel()
        p[vm] = sup.predict_proba(flat[vm])[:, 1].astype("float32")
        _w(out / f"mvi_supervised_{s}.tif", p.reshape(H, Wd), prof)
        summary["sites"][s] = {"equal_mean": float(np.nanmean(eq)),
                               "supervised_mean": float(np.nanmean(p)),
                               "supervised_extrapolated": s not in TRAIN_SITES}
        print(f"  {s:13s}: wrote mvi_equal + mvi_supervised  (eq_mean={np.nanmean(eq):.3f}, "
              f"sup_mean={np.nanmean(p):.3f}{' [extrap]' if s not in TRAIN_SITES else ''})")
    (ROOT / "outputs/sdm/mvi_rebuild.json").write_text(json.dumps(summary, indent=2))
    print("saved -> outputs/sdm/mvi_rebuild.json ; rasters -> outputs/vulnerability/mvi_{equal,supervised}_*.tif")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""O1 density calibration (review §16): calibrate the NDVI density cut-points against GEDI L2B canopy COVER.

Current density classes use uncalibrated NDVI thresholds (process/inference.density_from_ndvi:
t_open=0.3, t_mod=0.5, t_dense=0.7). FSI canopy-density bands are COVER-based: open 10-40%, moderate
40-70%, dense >=70%. Using gedi_cover_<site>.csv (GEDI L2B 'cover' [0-1] + Sentinel-2 NDVI at footprints),
we (1) measure NDVI<->cover correlation, (2) find the NDVI cut-points that best separate cover>=0.40
(moderate/dense) and cover>=0.70 (dense) by Youden's J, and (3) report calibrated vs current thresholds.
  python scripts/density_calibrate.py
"""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
CURRENT = {"t_open": 0.3, "t_mod": 0.5, "t_dense": 0.7}
COVER_BANDS = {"moderate>=0.40": 0.40, "dense>=0.70": 0.70}


def _youden_ndvi(ndvi, cover, thr):
    y = (cover >= thr).astype(int)
    if y.sum() < 20 or (1 - y).sum() < 20:
        return None
    fpr, tpr, t = roc_curve(y, ndvi)
    j = tpr - fpr
    return float(t[int(np.argmax(j))])


def load(site):
    f = ROOT / f"data/raw/gedi_cover_{site}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    if "cover" not in df or "NDVI" not in df:
        return None
    df = df[np.isfinite(df["cover"]) & np.isfinite(df["NDVI"])]
    cov = df["cover"].to_numpy(float)
    if cov.max() > 1.5:        # if stored as 0-100, rescale to 0-1
        cov = cov / 100.0
    return df["NDVI"].to_numpy(float), cov


def main():
    alln, allc = [], []
    per = {}
    for s in SITES:
        out = load(s)
        if out is None:
            print(f"  {s:13s}: skip (no gedi_cover csv)"); continue
        ndvi, cov = out
        alln.append(ndvi); allc.append(cov)
        r = float(np.corrcoef(ndvi, cov)[0, 1])
        per[s] = {"n": int(len(ndvi)), "r_ndvi_cover": round(r, 3), "cover_mean": round(float(cov.mean()), 3)}
        print(f"  {s:13s}: n={len(ndvi)} r(NDVI,cover)={r:+.3f} cover_mean={cov.mean():.2f}")
    if not alln:
        print("no cover data (export/unify not complete?)"); return 2
    N = np.concatenate(alln); C = np.concatenate(allc)
    r_all = float(np.corrcoef(N, C)[0, 1])
    calib = {k: _youden_ndvi(N, C, thr) for k, thr in COVER_BANDS.items()}
    print(f"\nPOOLED n={len(N)} r(NDVI,cover)={r_all:+.3f}")
    print(f"CURRENT NDVI thresholds: open={CURRENT['t_open']} moderate={CURRENT['t_mod']} dense={CURRENT['t_dense']}")
    print("CALIBRATED NDVI thresholds (Youden J vs GEDI cover):")
    for k, v in calib.items():
        print(f"   {k:16s} -> NDVI cut = {v:.3f}" if v is not None else f"   {k}: insufficient data")
    rec = {"current": CURRENT, "pooled_r_ndvi_cover": round(r_all, 3),
           "calibrated_ndvi": {k: (round(v, 3) if v is not None else None) for k, v in calib.items()},
           "per_site": per,
           "note": ("NDVI-cover correlation is the key diagnostic; if low, NDVI is a weak density proxy and "
                    "GEDI-cover-based density (or a cover regression) should replace NDVI thresholds.")}
    (ROOT / "outputs/sdm/density_calibration.json").write_text(json.dumps(rec, indent=2))
    print("saved -> outputs/sdm/density_calibration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

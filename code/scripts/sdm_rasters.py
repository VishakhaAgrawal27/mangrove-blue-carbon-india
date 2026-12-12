#!/usr/bin/env python
"""O4/O5 spatial outputs — suitability + carbon-at-risk RASTERS from the validated pivot models.

sdm_pivot.py produced JSON summaries; this produces the actual MAP deliverables. Per site:
  - suit_current_<site>.tif         : present mangrove occurrence probability (0-1)
  - suit_<site>_<ssp>.tif           : future suitability (elevation predictor shifted -RSLR; review §13.3)
  - loss_<site>_<ssp>.tif           : drowned mask (suitable now & mangrove, not suitable future)
  - carbon_at_risk_<site>_<ssp>.tif : carbon density (MgC/ha) on drowned pixels (InVEST-style, O5)
Model = validated tree ensemble (RF+ExtraTrees+GBM, AUC ~0.88-0.98, review §13.3) averaged; full-grid
prediction is row-chunked to bound RAM on the big sites. DEFLATE+predictor compression (review §10).

  python scripts/sdm_rasters.py --site muthupet
"""
from __future__ import annotations
import argparse, sys, glob
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

RSLR = {"ssp126_2050": 0.27, "ssp245_2050": 0.23, "ssp585_2050": 0.24, "ssp585_2100": 0.80}
ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))


def _w(path, arr, prof, dtype="float32", nodata=None):
    p = dict(prof); p.update(count=1, dtype=dtype, compress="deflate", predictor=2 if dtype != "float32" else 3,
                             tiled=True)
    if nodata is not None: p["nodata"] = nodata
    with rasterio.open(path, "w", **p) as d: d.write(arr.astype(dtype), 1)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--site", required=True); ap.add_argument("--year", default="2025")
    ap.add_argument("--n", type=int, default=40000); args = ap.parse_args(argv)
    rng = np.random.default_rng(0); site = args.site
    out = ROOT / "outputs" / "projections_sdm"; out.mkdir(parents=True, exist_ok=True)

    with rasterio.open(ROOT / f"outputs/extent/extent_{site}_{args.year}.tif") as e:
        ext = e.read(1); prof = e.profile; H, W = ext.shape
    elev = np.full((H, W), np.nan, np.float32)
    with rasterio.open(ROOT / f"data/raw/fabdem_{site}.tif") as f:
        reproject(rasterio.band(f, 1), elev, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=f.transform, src_crs=f.crs, resampling=Resampling.bilinear)
    dist = ndimage.distance_transform_edt(~(np.isfinite(elev) & (elev < 1.0))).astype(np.float32)
    valid = np.isfinite(elev) & np.isfinite(ext) & (ext >= 0)
    pres = valid & (ext == 1); absc = valid & (ext == 0)

    def samp(m, n): i = np.flatnonzero(m); return i[rng.choice(len(i), min(n, len(i)), replace=False)]
    flat = np.concatenate([samp(pres, args.n), samp(absc, args.n)])
    y = np.concatenate([np.ones(min(args.n, int(pres.sum()))), np.zeros(min(args.n, int(absc.sum())))])
    Xtr = np.column_stack([elev.ravel()[flat], dist.ravel()[flat]])
    mods = [RandomForestClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y),
            ExtraTreesClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y),
            GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0).fit(Xtr, y)]
    print(f"[{site}] {H}x{W} trained 3-member tree ensemble; predicting full grid (row-chunked)...")

    def predict_grid(eshift):
        p = np.full(H * W, np.nan, np.float32); ev = elev.ravel(); dv = dist.ravel(); vv = valid.ravel()
        step = max(1, 4_000_000 // W)  # rows per chunk
        for r0 in range(0, H, step):
            sl = slice(r0 * W, min((r0 + step) * W, H * W)); m = vv[sl]
            if not m.any(): continue
            Xc = np.column_stack([ev[sl][m] - eshift, dv[sl][m]])
            pp = np.mean([md.predict_proba(Xc)[:, 1] for md in mods], axis=0)
            seg = np.full(sl.stop - sl.start, np.nan, np.float32); seg[m] = pp; p[sl] = seg
        return p.reshape(H, W)

    cur = predict_grid(0.0); _w(out / f"suit_current_{site}.tif", cur, prof, nodata=np.nan)
    cur_bin = (cur >= 0.5)
    # carbon density for at-risk maps
    cfs = sorted(glob.glob(str(ROOT / f"outputs/carbon/carbon_total_{site}_*.tif")))
    carbon = None
    if cfs:
        with rasterio.open(cfs[-1]) as d: carbon = d.read(1)
    px_ha = (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
    print(f"  current suitable px={int(np.nansum(cur_bin))}")
    for ssp, r in RSLR.items():
        fut = predict_grid(r); fut_bin = fut >= 0.5
        loss = cur_bin & (ext == 1) & (~fut_bin)
        _w(out / f"loss_{site}_{ssp}.tif", loss.astype("uint8"), prof, dtype="uint8", nodata=0)
        car_lost = 0.0
        if carbon is not None:
            cr = np.where(loss & np.isfinite(carbon), carbon, 0).astype("float32")
            _w(out / f"carbon_at_risk_{site}_{ssp}.tif", cr, prof, nodata=0)
            car_lost = float(np.nansum(cr) * px_ha / 1e6)
        print(f"  {ssp:14s} RSLR={r:.2f}m drowned_px={int(loss.sum()):>9d} carbon_at_risk={car_lost:.3f} MtC")
    print(f"saved rasters -> outputs/projections_sdm/  (suit_current, loss_*, carbon_at_risk_*)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

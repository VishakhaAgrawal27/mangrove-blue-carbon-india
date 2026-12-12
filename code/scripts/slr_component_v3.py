#!/usr/bin/env python
"""Vulnerability-index SLR component under the corrected sea-level extraction (P39 step C3, F-065).

The SLR component is plugins/vuln_components._slr: exposure = clip(1 - e / h_max, 0, 1) on FABDEM elevation
resampled to the site's analysis grid, with h_max the site's median relative rise at SSP5-8.5 2050
(runners/module3._relative_slr_threshold: its own nearest cell, its own VLM). With the old extraction four of
five models dropped out at several sites. h_max is computed here by module3's OWN function at full precision,
in both modes (old extraction and fixed), from the SSP5-8.5 CMIP6 files streamed to data/raw/cmip6/ (where the
pipeline reads them) and deleted afterwards; rounded values reproduce the published raster only to ~4e-3.

  1 PARITY: rebuild each site's component with the OLD h_max; it must equal the published
    outputs/vulnerability/mvi_slr_<site>.tif (after module3's pooled min-max, which is the identity when the
    pooled range is [0, 1] -- checked, not assumed).
  2 Write outputs/vulnerability/mvi_slr_v3_<site>.tif with the NEW h_max, pooled min-max over the six sites.
Also writes outputs/sdm/slr_component_v3.json (parity, h_max old/new, share of pixels whose value changes).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, rasterio

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/src"))
from mangrove.process.raster import resample_to_grid          # noqa: E402  (as vuln_components._slr)
from mangrove.model.vulnerability import slr_exposure          # noqa: E402
from mangrove.config import load_config                         # noqa: E402
import mangrove.process.cmip6 as C                              # noqa: E402
from mangrove.runners.module3 import _relative_slr_threshold    # noqa: E402
import subprocess, shutil

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def _legacy_nearest(da, latv, lonv, lat, lon_q, var, nc_path):
    if latv.ndim == 1:
        return da.sel({latv.dims[0]: lat, lonv.dims[0]: lon_q}, method="nearest")
    d = (latv - lat) ** 2 + (lonv - lon_q) ** 2
    yy, xx = np.unravel_index(int(d.values.argmin()), d.shape)
    return da.isel({latv.dims[-2]: int(yy), latv.dims[-1]: int(xx)})


def hmax_both():
    cfg = load_config(); data = cfg.path("data"); cm = Path(data) / "raw" / "cmip6"
    fetched = not cm.exists()
    if fetched:
        cm.mkdir(parents=True)
        subprocess.run(["rclone", "copy", "gdrive:mangrove-project/cmip6", str(cm), "--include", "zos_*_ssp585.nc",
                        "--include", "zostoga_*_ssp585.nc", "--transfers", "4"], check=True)
    try:
        new = {s: float(_relative_slr_threshold(cfg, s, Path(data))) for s in SITES}
        keep = C._nearest_valid; C._nearest_valid = _legacy_nearest
        try:
            old = {s: float(_relative_slr_threshold(cfg, s, Path(data))) for s in SITES}
        finally:
            C._nearest_valid = keep
    finally:
        if fetched:
            shutil.rmtree(cm)
    return {s: {"old_median": old[s], "new_median": new[s]} for s in SITES}


def main():
    hm = hmax_both()
    raw_old, raw_new, pub, prof = {}, {}, {}, {}
    for s in SITES:
        with rasterio.open(ROOT / f"outputs/vulnerability/mvi_slr_{s}.tif") as r:
            pub[s] = r.read(1).astype(np.float64); prof[s] = r.profile
        elev = resample_to_grid(ROOT / f"data/raw/fabdem_{s}.tif", prof[s])[0]
        if hm[s]["old_median"] is None:
            raise SystemExit(f"{s}: no old h_max recorded")
        raw_old[s] = slr_exposure(elev, hm[s]["old_median"]); raw_new[s] = slr_exposure(elev, hm[s]["new_median"])
    def pooled(raw):
        v = np.concatenate([a[np.isfinite(a)] for a in raw.values()]); return float(v.min()), float(v.max())
    lo0, hi0 = pooled(raw_old); lo1, hi1 = pooled(raw_new)
    rep = {"pooled_range_old": [lo0, hi0], "pooled_range_new": [lo1, hi1], "sites": {}}
    bad = []
    for s in SITES:
        n0 = (raw_old[s] - lo0) / (hi0 - lo0)
        both = np.isfinite(n0) & np.isfinite(pub[s])
        mask_eq = np.array_equal(np.isfinite(n0), np.isfinite(pub[s]))
        diff = float(np.abs(n0[both] - pub[s][both]).max()) if both.any() else np.nan
        n1 = ((raw_new[s] - lo1) / (hi1 - lo1)).astype(np.float32)
        f = np.isfinite(n1)
        changed = float((np.abs(n1[f] - pub[s][f]) > 1e-6).mean())
        rep["sites"][s] = {"h_max_old": hm[s]["old_median"], "h_max_new": hm[s]["new_median"],
                           "parity_max_abs_diff": round(diff, 6), "finite_mask_equal": mask_eq,
                           "share_px_changed": round(changed, 6)}
        if not (mask_eq and diff < 1e-5):
            bad.append((s, diff, mask_eq))
        p = dict(prof[s]); p.update(dtype="float32", count=1, compress="deflate", predictor=3, tiled=True)
        with rasterio.open(ROOT / f"outputs/vulnerability/mvi_slr_v3_{s}.tif", "w", **p) as d:
            d.write(n1, 1)
        print(s, rep["sites"][s], flush=True)
    rep["parity"] = "PASS" if not bad else f"FAIL {bad}"
    (ROOT / "outputs/sdm/slr_component_v3.json").write_text(json.dumps(rep, indent=2))
    print("PARITY:", rep["parity"])
    if bad:
        for s in SITES:
            (ROOT / f"outputs/vulnerability/mvi_slr_v3_{s}.tif").unlink(missing_ok=True)
        raise SystemExit("published SLR component not reproduced with the old thresholds -- v3 rasters removed")


if __name__ == "__main__":
    main()

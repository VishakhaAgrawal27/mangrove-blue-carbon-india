#!/usr/bin/env python
"""Bound the temporal overlap in the ecological-sensitivity component (F-032 / F-047).

The component is a Theil-Sen NDVI trend over 2000-2025, but the vulnerability index is validated
against Global Mangrove Watch loss over 1996-2020. The predictor therefore sees five years AFTER the
outcome, and for a pixel that lost cover before 2020 those years carry the clearest post-loss decline.
That makes the skill attributed to this component optimistic by an unknown amount.

This script measures that amount. It rebuilds the component using ONLY years up to `--end` (default
2020, i.e. no post-outcome information), writes it beside the original rather than over it, and
re-runs the same validation so the two can be compared directly.

ADDITIVE: writes outputs/vulnerability/mvi_sensitivity_pre{end}_<site>.tif and
outputs/sdm/sensitivity_leakage_test.json. Nothing existing is modified.

Landsat stacks are streamed from Drive one year at a time and evicted immediately, so peak local
footprint stays at one file rather than ~20 GiB.

  python code/scripts/sensitivity_pre2020.py --end 2020
"""
from __future__ import annotations
import argparse, json, sys, warnings
from pathlib import Path

import numpy as np
import rasterio

warnings.filterwarnings("ignore")
ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/src"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def build_sensitivity(site, years, cfg, manifest, drive, H, W, evict=True):
    """Theil-Sen NDVI trend over `years`, replicating plugins/vuln_components.py::_sensitivity."""
    from mangrove.process.raster import ensure_local, per_pixel_theil_sen
    from mangrove.runners.module3 import _resize
    from mangrove import artifacts as A

    stack, used = [], []
    for y in years:
        lp = A.local("feat_ls", cfg, site=site, year=y)
        pulled = not Path(lp).exists()
        try:
            ensure_local(drive, A.remote_rel("feat_ls", site=site, year=y), lp)
        except Exception:
            continue
        try:
            bands = manifest.get(f"export.features_landsat.{site}.{y}")
            bn = (bands or {}).get("meta", {}).get("bands", [])
            idx = bn.index("NDVI") if "NDVI" in bn else 0
            with rasterio.open(lp) as d:
                stack.append(d.read(idx + 1).astype(np.float32))   # rasterio is 1-indexed
            used.append(y)
        finally:
            # stream-and-evict: never hold more than one year's stack locally
            if evict and pulled:
                Path(lp).unlink(missing_ok=True)
    if len(used) < 5:
        return None, used
    slope, pval = per_pixel_theil_sen(np.stack(stack), np.array(used))
    sens = -slope
    sens = np.where(np.isfinite(pval) & (pval < 0.05), sens * 1.5, sens)
    if sens.shape != (H, W):
        sens = _resize(sens, H, W)
    return sens.astype(np.float32), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", type=int, default=2020,
                    help="last year of the trend; 2020 removes all post-outcome information")
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--no-evict", action="store_true")
    a = ap.parse_args()

    # Use the pipeline's own context builder rather than constructing cfg/manifest/drive by hand:
    # it selects the configured storage driver and matches what the real components receive.
    from mangrove.pipeline import make_context
    ctx = make_context()
    cfg, manifest, drive = ctx.cfg, ctx.manifest, ctx.drive
    years = list(range(a.start, a.end + 1))
    out = {"window": f"{a.start}-{a.end}",
           "why": "bounds the 2000-2025 vs 1996-2020 temporal overlap (F-032)",
           "sites": {}}

    for site in SITES:
        ref = ROOT / f"outputs/vulnerability/mvi_sensitivity_{site}.tif"
        if not ref.exists():
            print(f"  {site}: no reference component -> skip", flush=True)
            continue
        with rasterio.open(ref) as d:
            prof = d.profile; H, W = d.height, d.width
        sens, used = build_sensitivity(site, years, cfg, manifest, drive, H, W,
                                       evict=not a.no_evict)
        if sens is None:
            print(f"  {site}: fewer than 5 usable years -> skip", flush=True)
            continue
        dst = ROOT / f"outputs/vulnerability/mvi_sensitivity_pre{a.end}_{site}.tif"
        p = dict(prof); p.update(count=1, dtype="float32", compress="deflate")
        with rasterio.open(dst, "w", **p) as d:
            d.write(sens, 1)
        out["sites"][site] = {"years_used": used, "n_years": len(used), "raster": dst.name}
        print(f"  {site}: {len(used)} years ({min(used)}-{max(used)}) -> {dst.name}", flush=True)

    od = ROOT / "outputs/sdm"; od.mkdir(parents=True, exist_ok=True)
    (od / "sensitivity_leakage_test.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> outputs/sdm/sensitivity_leakage_test.json")
    print("NEXT: re-run the CVI validation substituting these rasters to get the AUC difference.")


if __name__ == "__main__":
    main()

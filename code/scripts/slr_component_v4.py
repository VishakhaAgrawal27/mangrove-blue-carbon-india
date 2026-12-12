#!/usr/bin/env python
"""Vulnerability-index SLR component with the AR6-based threshold (v4; FINDINGS F-079, F-083).

The component is plugins/vuln_components._slr: exposure = clip(1 - e / h_max, 0, 1) on FABDEM elevation resampled
to the site's analysis grid, then min-max over the six sites pooled. h_max is the site's relative rise at SSP5-8.5
2050. v3 took it from the CMIP6 ocean term (slr_component_v3.json h_max_new); v4 takes it from
outputs/sdm/rslr_grid_owncell_v4.json (AR6 no-VLM median re-referenced to 2020 + site VLM), with module3's
0.1 m floor kept.

  1 PARITY: rebuild every site's component with the v3 h_max; it must equal outputs/vulnerability/mvi_slr_v3_<site>.tif
    (identical finite mask, max |diff| < 1e-5). Nothing is written otherwise.
  2 Write outputs/vulnerability/mvi_slr_<tag>_<site>.tif with the v4 h_max, pooled min-max over the six sites.
Report: outputs/sdm/slr_component_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, rasterio

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/src"))
from mangrove.process.raster import resample_to_grid          # noqa: E402  (as vuln_components._slr)
from mangrove.model.vulnerability import slr_exposure          # noqa: E402

SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="outputs/sdm/rslr_grid_owncell_v4.json")
    ap.add_argument("--tag", default="v4")
    a = ap.parse_args()
    v3 = json.loads((ROOT / "outputs/sdm/slr_component_v3.json").read_text())["sites"]
    grid = json.loads((ROOT / a.grid).read_text())
    h3 = {s: float(v3[s]["h_max_new"]) for s in SITES}
    h4 = {s: max(float(grid[s]["ssp585"]["2050"]), 0.1) for s in SITES}       # module3: max(median, 0.1)
    raw3, raw4, pub, prof = {}, {}, {}, {}
    for s in SITES:
        with rasterio.open(ROOT / f"outputs/vulnerability/mvi_slr_v3_{s}.tif") as r:
            pub[s] = r.read(1).astype(np.float64); prof[s] = r.profile
        elev = resample_to_grid(ROOT / f"data/raw/fabdem_{s}.tif", prof[s])[0]
        raw3[s] = slr_exposure(elev, h3[s]); raw4[s] = slr_exposure(elev, h4[s])

    def pooled(raw):
        v = np.concatenate([x[np.isfinite(x)] for x in raw.values()]); return float(v.min()), float(v.max())
    lo3, hi3 = pooled(raw3); lo4, hi4 = pooled(raw4)
    rep = {"grid": a.grid, "pooled_range_v3": [lo3, hi3], f"pooled_range_{a.tag}": [lo4, hi4], "sites": {}}
    bad, new = [], {}
    for s in SITES:
        n3 = (raw3[s] - lo3) / (hi3 - lo3)
        both = np.isfinite(n3) & np.isfinite(pub[s])
        mask_eq = bool(np.array_equal(np.isfinite(n3), np.isfinite(pub[s])))
        diff = float(np.abs(n3[both] - pub[s][both]).max()) if both.any() else float("nan")
        new[s] = ((raw4[s] - lo4) / (hi4 - lo4)).astype(np.float32)
        f = np.isfinite(new[s])
        rep["sites"][s] = {"h_max_v3": h3[s], f"h_max_{a.tag}": h4[s], "parity_max_abs_diff": diff,
                           "finite_mask_equal": mask_eq,
                           "share_px_changed_vs_v3": float((np.abs(new[s][f] - pub[s][f]) > 1e-6).mean()),
                           "mean_v3": float(np.nanmean(pub[s])), f"mean_{a.tag}": float(np.nanmean(new[s]))}
        if not (mask_eq and diff < 1e-5):
            bad.append((s, diff, mask_eq))
        print(s, rep["sites"][s], flush=True)
    rep["parity"] = "PASS" if not bad else f"FAIL {bad}"
    (ROOT / f"outputs/sdm/slr_component_{a.tag}.json").write_text(json.dumps(rep, indent=2))
    print("PARITY:", rep["parity"], flush=True)
    if bad:
        raise SystemExit("v3 SLR component not reproduced with the v3 thresholds -- nothing written")
    for s in SITES:
        p = dict(prof[s]); p.update(dtype="float32", count=1, compress="deflate", predictor=3, tiled=True)
        with rasterio.open(ROOT / f"outputs/vulnerability/mvi_slr_{a.tag}_{s}.tif", "w", **p) as d:
            d.write(new[s], 1)
    print(f"saved -> outputs/vulnerability/mvi_slr_{a.tag}_<site>.tif, outputs/sdm/slr_component_{a.tag}.json")


if __name__ == "__main__":
    main()

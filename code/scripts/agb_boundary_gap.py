#!/usr/bin/env python
"""Model-boundary gap in the corrected biomass map (P39 B3, F-068): both models on the SAME pixels.

The corrected map predicts pixels with a non-zero canopy-height value with the height model and all others
with the no-height model, so mapped biomass can change where the two meet. F-068 quantified that with each
model's mean over its OWN pixels, which mixes model difference with real biomass difference between areas
(ENGINEERING_PRINCIPLES section 21). Here the comparison is like-for-like:

  1 PARITY: the no-height model is retrained exactly as agb_remap_v3 trains it (its own train_stack_inner_es,
    data, feature list and predict) and must reproduce the corrected map on its own pixels (canopy height 0).
  2 It is then applied to the height-model pixels (canopy height > 0), where the map already holds the height
    model's prediction, so both models are evaluated on identical pixels.

Writes outputs/sdm/agb_boundary_gap.json (per site; resumable). New file only; touches no published output.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, rasterio

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import agb_remap_v3 as RM                               # reused verbatim: data, training, predict, fetch

OUT = ROOT / "outputs/sdm/agb_boundary_gap.json"
SITES = ["muthupet", "krishna", "kachchh", "coringa", "bhitarkanika", "sundarbans"]


def main():
    cfg = RM.load_config(); cfg_model = cfg.raw["model"]
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    out = json.loads(OUT.read_text()) if OUT.exists() else {"doc": __doc__.split("\n\n")[0], "sites": {}}
    for site in SITES:
        if out["sites"].get(site, {}).get("parity") == "PASS":
            print(site, "done -- skipped", flush=True); continue
        t0 = time.time()
        df = RM.load_gee_table(ROOT / f"data/raw/gedi_{site}.csv")
        bands = RM.raster_bands(manifest, site)
        prod = [c for c in df.columns if c not in RM.NON_FEATURE and df[c].dtype != object and c in bands]
        noh = [f for f in prod if f != "rh98"]; ih = bands.index("rh98")
        mask = RM.read_geotiff(ROOT / f"outputs/extent/extent_{site}_{RM.YEAR}.tif")[0][0]
        feat_path, evict = RM.fetch(site, False)
        mn = RM.train_stack_inner_es(df, noh, cfg_model)
        own, _, _, _ = RM.predict(feat_path, bands, mask, [(mn, noh, lambda b, n: ~(b[:, ih] > 0))])
        oth, _, _, _ = RM.predict(feat_path, bands, mask, [(mn, noh, lambda b, n: b[:, ih] > 0)])
        if evict:
            feat_path.unlink()
        with rasterio.open(ROOT / f"outputs/carbon/agb_v3_{site}_{RM.YEAR}.tif") as r:
            mp = r.read(1).astype(np.float32)
        o = np.isfinite(own); d = np.abs(own[o] - mp[o])
        rec = {"parity_px": int(o.sum()), "parity_mean_abs_diff": round(float(d.mean()), 6),
               "parity_max_abs_diff": round(float(d.max()), 6),
               "parity_mask_equal": bool(np.array_equal(o, np.isfinite(mp) & ~np.isfinite(oth)))}
        rec["parity"] = "PASS" if (rec["parity_mean_abs_diff"] < 0.01 and rec["parity_mask_equal"]) else "FAIL"
        h = np.isfinite(oth) & np.isfinite(mp)
        hm, nm = mp[h].astype(np.float64), oth[h].astype(np.float64)
        rec.update({"height_px": int(h.sum()),
                    "mean_height_model": round(float(hm.mean()), 3), "mean_no_height_model_same_px": round(float(nm.mean()), 3),
                    "mean_diff_height_minus_noheight": round(float((hm - nm).mean()), 3),
                    "rel_diff_of_means": round(float(hm.mean() / nm.mean() - 1), 4),
                    "median_pixel_diff": round(float(np.median(hm - nm)), 3),
                    "median_abs_pixel_diff": round(float(np.median(np.abs(hm - nm))), 3),
                    "seconds": round(time.time() - t0, 1)})
        del own, oth, mp, mask
        out["sites"][site] = rec; OUT.write_text(json.dumps(out, indent=2))
        print(site, json.dumps(rec), flush=True)
        if rec["parity"] != "PASS":
            raise SystemExit(f"{site}: retrained no-height model does not reproduce the map on its own pixels")
    print("saved ->", OUT)


if __name__ == "__main__":
    main()

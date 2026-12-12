#!/usr/bin/env python
"""Per-site R_s with each site's OWN ocean cell (P39 step D0; owner decision 2026-10-14, F-065).

rslr_grid_persite_v3.json gives every site the Sundarbans BASIN ocean term plus its own VLM, as the published
convention did. Kachchh is on the Arabian Sea and the four other sites have their own nearest ocean cells, so
here R_s(site) = own ocean term (five-model median at the site's nearest CMIP6 cell with data, from
rslr_grid_v3.py's diagnostics) + VLM_site/1000 * (year - 2020), rounded to 3 dp like every project R_s grid.

Self-check: the Sundarbans own cell IS the basin cell, so its row must equal rslr_grid_persite_v3.json exactly
(to the 0.001 grid precision); anything else means the two sources disagree and nothing is written.

Writes outputs/sdm/rslr_grid_owncell_v3.json in the per-site format {site: {scenario: {year: m}}} that
o4o5_horizons.py / o4o5_tidal.py read directly and sdm_projection_v2.py / o4o5_bounds_v2.py read via
--rslr-persite-json.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))


def main():
    diag = json.loads((ROOT / "outputs/sdm/rslr_v3_diagnostics.json").read_text())["own_ocean_term_vs_basin"]
    ref = json.loads((ROOT / "outputs/sdm/rslr_grid_persite_v3.json").read_text())
    vlm = ref["_meta"]["vlm_mm_per_yr"]
    out = {}
    for s, d in diag.items():
        out[s] = {sc: {y: round(v + vlm[s] / 1000.0 * (int(y) - 2020), 3) for y, v in ys.items()}
                  for sc, ys in d["own"].items()}
    bad = [(sc, y, out["sundarbans"][sc][y], ref["sundarbans"][sc][y])
           for sc in out["sundarbans"] for y in out["sundarbans"][sc]
           if abs(out["sundarbans"][sc][y] - ref["sundarbans"][sc][y]) > 0.0011]
    if bad:
        raise SystemExit(f"Sundarbans own-cell != basin-based grid: {bad}")
    out["_meta"] = {"source": "rslr_v3_diagnostics.json own ocean term + site VLM (rslr_grid_persite_v3 _meta)",
                    "rule": "R_s(site) = own-cell five-model median ocean term + VLM_site/1000*(year-2020), 3 dp",
                    "self_check": "Sundarbans row equals rslr_grid_persite_v3.json to 0.001",
                    "vlm_mm_per_yr": vlm}
    (ROOT / "outputs/sdm/rslr_grid_owncell_v3.json").write_text(json.dumps(out, indent=2))
    for s in diag:
        print(f"{s:13s} ssp585: " + "  ".join(f"{y}={out[s]['ssp585'][y]:.3f}" for y in out[s]["ssp585"]))
    print("self-check PASS; saved -> outputs/sdm/rslr_grid_owncell_v3.json")


if __name__ == "__main__":
    main()

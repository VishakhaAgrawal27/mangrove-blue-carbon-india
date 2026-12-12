#!/usr/bin/env python
"""Per-site relative sea-level rise R_s from the IPCC AR6 regional projections (v4; FINDINGS F-079, F-083).

The v3 grid (rslr_grid_owncell_v3.py) used the CMIP6 ocean term (zos + zostoga) only, so it had no ice-sheet or
glacier contribution. Here the ocean, ice and land-water terms come from the AR6 medium-confidence projections
WITHOUT their vertical-land-motion term (data/raw/ar6, PROVENANCE.json), and each site's own land motion is added:

  R_s(site, ssp, year) = [AR6_novlm_median(year) - AR6_novlm_median(2020)] / 1000 + VLM_site / 1000 * (year - 2020)

at the AR6 1-degree grid point nearest the site's AOI centre (the reference point v3 used) that has data in all
three scenarios. Subtracting the 2020 median puts the rise on the project's 2020 base year. Rounded to 3 dp like
every project R_s grid. AR6 does not publish samples here, so the difference of medians is used.

Pre-registered checks (values read from the same files on 2026-10-27, SSP5-8.5 median, mm vs 1995-2014):
grid point 22N 89E -> 2020 40, 2050 208, 2100 735; grid point 10N 80E -> 48, 234, 794. Nothing is written if any
differs.

Writes (tag = --tag): outputs/sdm/rslr_grid_owncell_<tag>.json ({site: {ssp: {year: m}}}, read by
sdm_projection_v2 / o4o5_bounds_v2 via --rslr-persite-json and by o4o5_horizons / o4o5_tidal via --rslr),
outputs/sdm/rslr_grid_<tag>.json (the Sundarbans row as the basin grid, read via --anchors-json), and
outputs/sdm/rslr_<tag>_ar6_diagnostics.json (chosen points, distances, neighbour spread, 17th/83rd percentiles).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
import yaml

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]   # order of the v3 grid
SSPS = ["ssp126", "ssp245", "ssp585"]
YEARS = [2020, 2030, 2040, 2050, 2070, 2100]
QS = [0.17, 0.5, 0.83]
PREREG = {(22.0, 89.0): (40, 208, 735), (10.0, 80.0): (48, 234, 794)}


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def load(ssp):
    d = nc.Dataset(ROOT / f"data/raw/ar6/total_{ssp}_medium_confidence_values.nc")
    d.set_auto_maskandscale(False)
    v = d["sea_level_change"]
    q = np.asarray(d["quantiles"][:], float); yrs = [int(y) for y in d["years"][:]]
    qi = [int(np.argmin(np.abs(q - x))) for x in QS]
    assert all(abs(q[i] - x) < 1e-9 for i, x in zip(qi, QS)), (q[qi], QS)
    yi = [yrs.index(y) for y in YEARS]
    sf = float(getattr(v, "scale_factor", 1.0)); fill = int(v._FillValue)
    raw = np.stack([np.asarray(v[i, :, :])[yi, :] for i in qi])            # (nq, nyears, nloc)
    out = dict(locs=np.asarray(d["locations"][:]), lat=np.asarray(d["lat"][:], float),
               lon=np.asarray(d["lon"][:], float), mm=np.where(raw == fill, np.nan, raw * sf),
               units=str(getattr(v, "units", "?")))
    d.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "code/config/params_v4.yaml"))
    ap.add_argument("--vlm-set", default="main", help="main | vlm_low | vlm_high (params 'sensitivity' block)")
    ap.add_argument("--tag", default="v4")
    a = ap.parse_args()
    P = yaml.safe_load(Path(a.params).read_text())
    vlm = ({s: float(P["sites"][s]["vlm_mm_per_yr"]) for s in SITES} if a.vlm_set == "main"
           else {s: float(P["sensitivity"][a.vlm_set][s]) for s in SITES})
    bbox = {s: v["bbox"] for s, v in yaml.safe_load((ROOT / "code/config/sites.yaml").read_text())["sites"].items()}

    D = {s: load(s) for s in SSPS}
    ref = D["ssp585"]
    for s in SSPS:
        assert np.array_equal(D[s]["locs"], ref["locs"]), s
        assert D[s]["units"] == "mm", D[s]["units"]
    grid = ref["locs"] >= 1_000_000_000
    imed = QS.index(0.5)
    valid = grid & np.all([np.isfinite(D[s]["mm"][imed]).all(0) for s in SSPS], axis=0)

    for (la, lo), want in PREREG.items():                                   # pre-registered parity
        i = np.where(grid & (np.abs(ref["lat"] - la) < 1e-6) & (np.abs(ref["lon"] - lo) < 1e-6))[0]
        assert len(i) == 1, (la, lo, i)
        got = tuple(int(round(ref["mm"][imed, YEARS.index(y), i[0]])) for y in (2020, 2050, 2100))
        if got != want:
            raise SystemExit(f"pre-registered check FAILED at {la}N {lo}E: got {got}, want {want}")
        print(f"pre-registered check PASS at {la}N {lo}E: {got}")

    out, diag = {}, {}
    for s in SITES:
        b = bbox[s]; clat, clon = 0.5 * (b[1] + b[3]), 0.5 * (b[0] + b[2])
        dist = hav(clat, clon, ref["lat"], ref["lon"])
        cand = np.where(valid)[0]; i = int(cand[np.argmin(dist[cand])])
        out[s] = {}
        for sc in SSPS:
            med = D[sc]["mm"][imed, :, i]
            out[s][sc] = {str(y): round((med[k] - med[0]) / 1000.0 + vlm[s] / 1000.0 * (y - 2020), 3)
                          for k, y in enumerate(YEARS) if y != 2020}
        near = cand[dist[cand] <= 160.0]
        diag[s] = {"centre": [round(clon, 4), round(clat, 4)], "ar6_location_id": int(ref["locs"][i]),
                   "ar6_point": [float(ref["lon"][i]), float(ref["lat"][i])], "dist_km": round(float(dist[i]), 1),
                   "vlm_mm_per_yr": vlm[s], "median_2020_mm": {sc: float(D[sc]["mm"][imed, 0, i]) for sc in SSPS},
                   "n_points_within_160km": int(len(near)),
                   "spread_within_160km_m_ssp585_2050_2100": [
                       [round(float(np.nanmin(D["ssp585"]["mm"][imed, YEARS.index(y), near] - D["ssp585"]["mm"][imed, 0, near])) / 1000, 3),
                        round(float(np.nanmax(D["ssp585"]["mm"][imed, YEARS.index(y), near] - D["ssp585"]["mm"][imed, 0, near])) / 1000, 3)]
                       for y in (2050, 2100)],
                   "p17_p83_m_rel2020_excl_vlm": {sc: {str(y): [round((D[sc]["mm"][q, k, i] - D[sc]["mm"][q, 0, i]) / 1000, 3)
                                                              for q in (0, 2)]
                                                         for k, y in enumerate(YEARS) if y in (2050, 2100)}
                                                  for sc in SSPS}}
    meta = {"source": "IPCC AR6 regional sea-level projections, medium confidence, no-VLM total (Garner et al. 2021, "
                      "10.5281/zenodo.5914709; data/raw/ar6/PROVENANCE.json), median, nearest AR6 grid point with data "
                      "to the site AOI centre, re-referenced to 2020, plus site VLM",
            "rule": "R_s = [AR6_novlm_median(year) - AR6_novlm_median(2020)]/1000 + VLM_site/1000*(year-2020), 3 dp",
            "base_year": 2020, "params": str(a.params), "vlm_set": a.vlm_set, "vlm_mm_per_yr": vlm,
            "script": "code/scripts/rslr_grid_v4_ar6.py"}
    out["_meta"] = meta
    basin = {sc: out["sundarbans"][sc] for sc in SSPS}
    basin["_meta"] = dict(meta, source=meta["source"] + " (Sundarbans row; the basin grid)")
    sdm = ROOT / "outputs/sdm"
    (sdm / f"rslr_grid_owncell_{a.tag}.json").write_text(json.dumps(out, indent=2))
    (sdm / f"rslr_grid_{a.tag}.json").write_text(json.dumps(basin, indent=2))
    (sdm / f"rslr_{a.tag}_ar6_diagnostics.json").write_text(json.dumps(diag, indent=2))
    for s in SITES:
        print(f"{s:13s} pt {diag[s]['ar6_point']} {diag[s]['dist_km']:6.1f} km  VLM {vlm[s]:4.1f}  ssp585: "
              + "  ".join(f"{y}={out[s]['ssp585'][y]:.3f}" for y in out[s]["ssp585"]))
    print(f"saved -> outputs/sdm/rslr_grid_owncell_{a.tag}.json, rslr_grid_{a.tag}.json, rslr_{a.tag}_ar6_diagnostics.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Relative sea-level grids from all five CMIP6 models (P39 step C2, finding F-065).

The published grids (outputs/sdm/rslr_grid.json, rslr_grid_persite.json) rest on ACCESS-CM2 alone:
process/cmip6.site_annual_series took the grid cell nearest each site without checking that it was ocean,
so four of the five models returned all-NaN sea level and dropped out of the median; four cells were then
overwritten with earlier anchor values (0.27, 0.23, 0.24, 0.80 m). The builder of those grids was not saved.
This script is that builder, saved, and runs in two modes:

  --legacy   old extraction (plain nearest cell). Must reproduce rslr_grid.json _meta.raw_derived exactly
             (the ACCESS-CM2-only values) before the corrected mode is trusted.
  default    nearest cell WITH DATA (cmip6._nearest_valid), all five models, median per scenario/year.

Construction mirrors process/climate_assemble.future_climate exactly: relative_sea_level(zos, zostoga) as
the rise from the 2015-2020 mean, plus vertical land motion VLM/1000*(year-2020); a series ending one year short of 2100 (EC-Earth3
ssp126, final ESGF chunk absent) is extended by that model's own 2090-2099 trend and reported; a model without zostoga
(GFDL-ESM4) takes the mean thermosteric series of the others. The basin grid is the Sundarbans value
(as published); per-site R_s = basin ocean term (Sundarbans VLM removed) + that site's VLM (as published).
Also reported, as diagnostics only: each site's OWN ocean term, and the vulnerability-index SLR threshold
h_max (SSP5-8.5, 2050, site's own cell and VLM; runners/module3._relative_slr_threshold) old vs new.

CMIP6 files are streamed from gdrive:mangrove-project/cmip6/ to tmp_cmip6/ and deleted afterwards.
Outputs (new files): outputs/sdm/rslr_grid_v3.json, rslr_grid_persite_v3.json, rslr_v3_diagnostics.json
(legacy mode writes only outputs/sdm/rslr_v3_legacy_parity.json).
"""
from __future__ import annotations
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove.config import load_config                    # noqa: E402
import mangrove.process.cmip6 as C                          # noqa: E402

SCEN = ["ssp126", "ssp245", "ssp585"]
YEARS = [2030, 2040, 2050, 2070, 2100]
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
TMP = ROOT / "tmp_cmip6"
EXTENDED: list = []            # one-year end extensions applied (reported in the output)
JUMPS: dict = {}               # largest year-to-year change per series (plausibility, reported)


def _legacy_nearest(da, latv, lonv, lat, lon_q, var, nc_path):
    """The pre-fix behaviour: the plain nearest cell, even when it has no data."""
    if latv.ndim == 1:
        return da.sel({latv.dims[0]: lat, lonv.dims[0]: lon_q}, method="nearest")
    d = (latv - lat) ** 2 + (lonv - lon_q) ** 2
    yy, xx = np.unravel_index(int(d.values.argmin()), d.shape)
    return da.isel({latv.dims[-2]: int(yy), latv.dims[-1]: int(xx)})


def fetch(scenarios):
    TMP.mkdir(exist_ok=True)
    inc = sum([["--include", f"zos_*_{s}.nc", "--include", f"zostoga_*_{s}.nc"] for s in scenarios], [])
    subprocess.run(["rclone", "copy", "gdrive:mangrove-project/cmip6", str(TMP), *inc, "--transfers", "4"],
                   check=True)


def site_slr(cfg, site, scen, gcm, with_vlm=True):
    """Annual relative rise (m) at the site centre, exactly as future_climate builds slr_rel."""
    s = cfg.site(site); lon = 0.5 * (s.bbox[0] + s.bbox[2]); lat = 0.5 * (s.bbox[1] + s.bbox[3])
    zos = TMP / f"zos_{gcm}_{scen}.nc"; zg = TMP / f"zostoga_{gcm}_{scen}.nc"
    if not zos.exists():
        raise SystemExit(f"missing {zos.name}")
    if not zg.exists():
        avail = [TMP / f"zostoga_{g}_{scen}.nc" for g in cfg.raw["gcms"]]
        zg = C.ensemble_mean_zostoga([p for p in avail if p.exists()], lon, lat)
    sl = C.relative_sea_level(zos, zg, lon, lat)
    vlm = s.vlm_mm_yr if hasattr(s, "vlm_mm_yr") else s.vlm_mm_per_yr
    yrs = sl.index.to_numpy(float)
    out = pd.Series(sl.to_numpy() + ((vlm / 1000.0) * (yrs - 2020) if with_vlm else 0.0), index=sl.index)
    full = out.reindex(range(int(out.index.min()), int(out.index.max()) + 1)).interpolate(limit_direction="both")
    last, need = int(full.index.max()), max(YEARS)
    if not np.isfinite(full.to_numpy(float)).any():
        return full, vlm                  # all-NaN model (the pre-fix land-cell dropout): reported as missing
    if last < need:
        if need - last > 1 or not np.isfinite(full.get(last, np.nan)):
            raise SystemExit(f"{gcm}/{scen} at {site}: series ends {last}, {need - last} years short of {need}")
        # One missing final year (EC-Earth3 ssp126 ends 2099): extend by the model's own 2090-2099 linear
        # trend rather than drop the model from the median; recorded in the output metadata.
        tail = full.loc[last - 9:last]
        slope = float(np.polyfit(tail.index.to_numpy(float), tail.to_numpy(float), 1)[0])
        full.loc[need] = float(full.loc[last]) + slope * (need - last)
        EXTENDED.append({"gcm": gcm, "scenario": scen, "site": site, "last_year": last,
                         "value_last": round(float(full.loc[last]), 4), "trend_mm_yr": round(slope * 1000, 2),
                         "value_extended": round(float(full.loc[need]), 4)})
    jump = float(np.nanmax(np.abs(np.diff(full.to_numpy(float))))) if len(full) > 1 else 0.0
    JUMPS[(gcm, scen, site)] = round(jump, 3)
    if jump > 0.5:
        raise SystemExit(f"{gcm}/{scen} at {site}: year-to-year change of {jump:.2f} m -- not a physical sea-level "
                         f"series; inspect the input files")
    return full, vlm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="store_true"); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); gcms = list(cfg.raw["gcms"])
    if a.legacy:
        C._nearest_valid = _legacy_nearest
    fetch(SCEN)
    per = {}                                       # per[scen][gcm] = {year: value} at the Sundarbans
    for sc in SCEN:
        per[sc] = {}
        for g in gcms:
            ser, _ = site_slr(cfg, "sundarbans", sc, g)
            per[sc][g] = {y: (round(float(ser.get(y)), 3) if np.isfinite(ser.get(y, np.nan)) else None)
                          for y in YEARS}
    if a.legacy:
        ref = json.loads((ROOT / "outputs/sdm/rslr_grid.json").read_text())["_meta"]["raw_derived"]
        rows, bad = {}, []
        for sc in SCEN:
            rows[sc] = {}
            for y in YEARS:
                vals = [v[y] for v in per[sc].values() if v[y] is not None]
                med = round(float(np.median(vals)), 3) if vals else None
                rows[sc][str(y)] = {"median": med, "n_models": len(vals), "published_raw": ref[sc][str(y)]}
                if med is None or abs(med - ref[sc][str(y)]) > 0.0005:
                    bad.append((sc, y, med, ref[sc][str(y)]))
        out = {"mode": "legacy extraction (plain nearest cell)", "rows": rows, "per_model": per,
               "parity": "PASS" if not bad else f"FAIL {bad}"}
        (ROOT / "outputs/sdm/rslr_v3_legacy_parity.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(rows, indent=1)); print("PARITY:", out["parity"])
        if not a.keep:
            shutil.rmtree(TMP)
        return 0 if not bad else 1

    # ---- corrected mode: basin grid (Sundarbans, as published) from the five-model median
    basin, nmod = {}, {}
    for sc in SCEN:
        basin[sc], nmod[sc] = {}, {}
        for y in YEARS:
            vals = [v[y] for v in per[sc].values() if v[y] is not None]
            if len(vals) != len(gcms):
                raise SystemExit(f"{sc} {y}: only {len(vals)} of {len(gcms)} models have data -- not writing a "
                                 f"median that silently drops models")
            basin[sc][str(y)] = round(float(np.median(vals)), 3); nmod[sc][str(y)] = len(vals)
    vlm = {s: (cfg.site(s).vlm_mm_yr if hasattr(cfg.site(s), "vlm_mm_yr") else cfg.site(s).vlm_mm_per_yr)
           for s in SITES}
    persite = {}
    for s in SITES:
        persite[s] = {sc: {str(y): round(basin[sc][str(y)] - vlm["sundarbans"] / 1000 * (y - 2020)
                                         + vlm[s] / 1000 * (y - 2020), 3) for y in YEARS} for sc in SCEN}
    meta = {"source": "five-model median (ACCESS-CM2, EC-Earth3, GFDL-ESM4, INM-CM5-0, MPI-ESM1-2-HR) of "
                      "zos + zostoga rise from the 2015-2020 mean + VLM, at the nearest CMIP6 cell with data "
                      "to the Sundarbans centre (code/scripts/rslr_grid_v3.py)",
            "base_year": 2020, "n_models": nmod, "per_model_sundarbans": per,
            "replaces": "rslr_grid.json (ACCESS-CM2 only, four anchors overwritten); kept for parity",
            "persite": "R_s(site) = basin value - Sundarbans VLM term + site VLM term (as published)",
            "end_year_extensions": [e for e in EXTENDED if e["site"] == "sundarbans"],
            "max_annual_change_m_sundarbans": {f"{g}/{sc}": v for (g, sc, st), v in JUMPS.items() if st == "sundarbans"},
            "vlm_mm_per_yr": vlm}
    (ROOT / "outputs/sdm/rslr_grid_v3.json").write_text(json.dumps({**basin, "_meta": meta}, indent=2))
    (ROOT / "outputs/sdm/rslr_grid_persite_v3.json").write_text(json.dumps({**persite, "_meta": meta}, indent=2))

    # ---- diagnostics: each site's own ocean term; vulnerability h_max old vs new
    diag = {"own_ocean_term_vs_basin": {}, "hmax_ssp585_2050": {}}
    for s in SITES:
        own = {}
        for sc in SCEN:
            vals = {y: [] for y in YEARS}
            for g in gcms:
                ser, _ = site_slr(cfg, s, sc, g, with_vlm=False)
                for y in YEARS:
                    vals[y].append(float(ser.get(y)))
            own[sc] = {str(y): round(float(np.median(vals[y])), 3) for y in YEARS}
        diag["own_ocean_term_vs_basin"][s] = {
            "own": own,
            "basin_ocean": {sc: {str(y): round(basin[sc][str(y)] - vlm["sundarbans"] / 1000 * (y - 2020), 3)
                                 for y in YEARS} for sc in SCEN}}
        new = [float(site_slr(cfg, s, "ssp585", g)[0].get(2050)) for g in gcms]
        C_nv = C._nearest_valid; C._nearest_valid = _legacy_nearest
        try:
            old = [site_slr(cfg, s, "ssp585", g)[0].get(2050) for g in gcms]
        finally:
            C._nearest_valid = C_nv
        old = [float(v) for v in old if np.isfinite(v)]
        diag["hmax_ssp585_2050"][s] = {"new_median": round(float(np.median(new)), 3), "new_n": len(new),
                                       "old_median": round(float(np.median(old)), 3) if old else None,
                                       "old_n": len(old)}
    diag["end_year_extensions_all_sites"] = EXTENDED
    (ROOT / "outputs/sdm/rslr_v3_diagnostics.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps({"basin": basin, "n_models": nmod}, indent=1))
    print(json.dumps(diag["hmax_ssp585_2050"], indent=1))
    if not a.keep:
        shutil.rmtree(TMP)
    print("saved -> outputs/sdm/rslr_grid_v3.json, rslr_grid_persite_v3.json, rslr_v3_diagnostics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

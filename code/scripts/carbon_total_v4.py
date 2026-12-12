#!/usr/bin/env python
"""Carbon maps with versioned carbon fraction and root:shoot, and the per-pixel soil-carbon SD (v4; F-081, F-085).

The biomass maps do not change (outputs/carbon/agb_v3_<site>_2025.tif, band 1). Total carbon is rebuilt exactly as
agb_remap_v3.py built carbon_total_v3: SOC = resample_to_grid(Maxwell mean, site grid), NaN -> 0, clipped at 0;
c_total = analysis.carbon.carbon_components(agb, SOC, root_to_shoot, carbon_fraction, pools)['c_total'].

GATE (pre-registered, per site, before anything is written): with the --gate-params values (params_v3.yaml) the
rebuilt c_total must match carbon_total_v3_<site>_2025.tif with identical NaN masks and max |diff| <= 1e-3 Mg C/ha.

Writes, per site: outputs/carbon/carbon_total_<tag>_<site>_2025.tif (c_total with --params values) and, when the
params' soc_unc mode is maxwell_pi95, outputs/carbon/soc_sd_<tag>_<site>_2025.tif = (upper - lower) / 4 from the
Maxwell 95 % prediction-interval layers resampled the same way. Summary: outputs/sdm/carbon_total_<tag>.json.
carbon_components is elementwise, so it is evaluated in row blocks (identical values, lower memory).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove.config import load_config                                        # noqa: E402
from mangrove.process.raster import write_geotiff, resample_to_grid            # noqa: E402
from mangrove.analysis.carbon import carbon_components                         # noqa: E402
from mangrove import params as PM                                              # noqa: E402

SITES = ["muthupet", "krishna", "coringa", "bhitarkanika", "kachchh", "sundarbans"]
YEAR = 2025
BLOCK = 1024


def _soc(path, prof, cover=False):
    s = resample_to_grid(path, prof)[0]
    covered = s > -32768                       # Maxwell no-data comes through the warp as -32768, then becomes 0
    s = np.clip(np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)        # as agb_remap_v3
    return (s, covered) if cover else s


def _compose(agb, soc, rho, cf, pools):
    out = np.empty(agb.shape, np.float32)
    for r0 in range(0, agb.shape[0], BLOCK):
        out[r0:r0 + BLOCK] = carbon_components(agb[r0:r0 + BLOCK], soc[r0:r0 + BLOCK], root_to_shoot=rho,
                                               carbon_fraction=cf, pools=pools)["c_total"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--gate-params", default=str(ROOT / "code/config/params_v3.yaml"))
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--soc-bounds-dir", default=str(ROOT / "data/raw/soc/clip"),
                    help="site windows <site>__<layer file> written by maxwell_bounds_clip.py")
    ap.add_argument("--gate-only", action="store_true", help="run the v3 rebuild gate and write nothing")
    a = ap.parse_args()
    import rasterio
    P, G = PM.Params(a.params), PM.Params(a.gate_params)
    cfg = load_config(); pools = cfg.carbon_pools
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    soc_mean = Path(manifest["download.maxwell_soc"]["meta"]["files"][0])
    want_bounds = P.soc_unc["mode"] == "maxwell_pi95" and not a.gate_only
    summ_p = ROOT / f"outputs/sdm/carbon_total_{a.tag}.json"
    summ = json.loads(summ_p.read_text()) if summ_p.exists() else {
        "doc": __doc__.split("\n\n")[0], "params": a.params, "gate_params": a.gate_params, "sites": {}}
    for site in a.sites.split(","):
        t0 = time.time()
        bounds = None
        if want_bounds:
            bounds = tuple(Path(a.soc_bounds_dir) / f"{site}__{P.soc_unc[k]}" for k in ("lower", "upper"))
            for b in bounds:
                if not b.exists():
                    raise SystemExit(f"missing Maxwell bound window {b} (run maxwell_bounds_clip.py)")
        with rasterio.open(ROOT / f"outputs/carbon/agb_v3_{site}_{YEAR}.tif") as r:
            agb = r.read(1); prof = r.profile
        with rasterio.open(ROOT / f"outputs/carbon/carbon_total_v3_{site}_{YEAR}.tif") as r:
            pub = r.read(1)
        soc, covered = _soc(soc_mean, prof, cover=True)
        # ---- gate: v3 values must rebuild the published v3 map ----
        c3 = _compose(agb, soc, G.rho(site), G.cf, pools)
        fin_eq = bool(np.array_equal(np.isfinite(c3), np.isfinite(pub)))
        ok = np.isfinite(c3) & np.isfinite(pub)
        d = np.abs(c3[ok].astype(np.float64) - pub[ok])
        gate = {"finite_mask_equal": fin_eq, "px": int(ok.sum()), "max_abs_diff": float(d.max()),
                "exact_equal_frac": float((d == 0).mean())}
        gate["pass"] = fin_eq and gate["max_abs_diff"] <= 1e-3
        del c3, d, pub
        print(f"[{site}] gate {gate}", flush=True)
        if a.gate_only:
            continue
        if not gate["pass"]:
            summ["sites"][site] = {"gate_v3_rebuild": gate}; summ_p.write_text(json.dumps(summ, indent=2))
            raise SystemExit(f"{site}: v3 rebuild gate FAILED -- nothing written for this site")
        # ---- requested parameters ----
        with rasterio.open(ROOT / f"outputs/extent/extent_{site}_{YEAR}.tif") as r:
            ext = r.read(1)
        m = (ext == 1) & np.isfinite(agb)          # = (ext == 1) & isfinite(c_total): c is finite exactly where AGB is
        mc, mu = m & covered, m & ~covered
        fill = P.fills(site)                       # F-087: uncovered mangrove takes the covered-pixel mean
        fill_val = float(soc[mc].mean(dtype=np.float64)) if fill else None
        socf = soc
        if fill:
            socf = soc.copy(); socf[mu] = fill_val
            write_geotiff(ROOT / f"outputs/carbon/soc_filled_{a.tag}_{site}_{YEAR}.tif", mu.astype(np.float32), prof)
        c = _compose(agb, socf, P.rho(site), P.cf, pools)
        write_geotiff(ROOT / f"outputs/carbon/carbon_total_{a.tag}_{site}_{YEAR}.tif", c, prof)
        px = P.px_ha(prof)
        S = lambda x, k: float(np.sum(x[k], dtype=np.float64) * px / 1e6)          # noqa: E731  Mt C over mask k
        rec = {"gate_v3_rebuild": gate, "root_to_shoot": P.rho(site), "carbon_fraction": P.cf,
               "pixel_area": P.pixel_area, "px_ha": px, "mangrove_px": int(m.sum()),
               "frac_mangrove_px_with_maxwell_soc": float(covered[m].mean()),
               "soc_gap_fill": fill, "soc_fill_value_t_ha": fill_val, "filled_px": int(mu.sum()) if fill else 0,
               "biomass_c_MtC": float(np.nansum((P.cf * (1 + P.rho(site)) * agb[m]).astype(np.float64)) * px / 1e6),
               "soc_MtC": S(socf, m), "soc_covered_only_MtC": S(soc, m), "soc_filled_MtC": S(socf, mu) if fill else 0.0,
               "total_MtC": S(c, m)}
        del c
        if bounds:
            lo, hi = _soc(bounds[0], prof), _soc(bounds[1], prof)
            sd = np.clip((hi - lo) / 4.0, 0.0, None).astype(np.float32)
            inside = (lo[mc] <= soc[mc]) & (soc[mc] <= hi[mc])            # covered pixels only
            if fill:                                                      # uncovered: covered-pixel means
                lo[mu] = lo[mc].mean(dtype=np.float64); hi[mu] = hi[mc].mean(dtype=np.float64)
                sd[mu] = sd[mc].mean(dtype=np.float64)
            write_geotiff(ROOT / f"outputs/carbon/soc_sd_{a.tag}_{site}_{YEAR}.tif", sd, prof)
            rec.update({"soc_lower95_MtC": S(lo, m), "soc_upper95_MtC": S(hi, m), "soc_sd_MtC_fullcorr": S(sd, m),
                        "soc_sd_MtC_fullcorr_covered_only": S(sd, mc),
                        "frac_covered_px_lower_le_mean_le_upper": float(inside.mean())})
            del lo, hi, sd
        rec["seconds"] = round(time.time() - t0, 1)
        summ["sites"][site] = rec; summ_p.write_text(json.dumps(summ, indent=2))
        print(f"[{site}] {json.dumps({k: v for k, v in rec.items() if k != 'gate_v3_rebuild'})}", flush=True)
        del agb, soc, socf, ext, m, mc, mu, covered
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

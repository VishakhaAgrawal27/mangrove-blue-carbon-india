"""O4 TIDAL-DATUM refinement (extension C1): a datum-referenced SLR squeeze as an independent
cross-check of the datum-independent relative-niche squeeze (o4o5_bounds / o4o5_horizons).

Motivation (PROJECT_REVIEW sec 13.3): FABDEM absolute elevation sits ~4.5 m over intertidal
mangroves (canopy + datum bias vs the local tidal frame), so a naive "elev < RSLR" model drowns an
implausible 0.4%. The project mitigated this with the RELATIVE-niche squeeze (shift the learned niche
by RSLR). The review's stated proper fix was to reference elevation to the LOCAL TIDAL DATUM (MSL +
tidal range -> MHWS) before the squeeze. This script implements that as a validation layer.

METHOD (per site):
  1. Mangrove-pixel FABDEM elevations occupy the upper intertidal. Calibrate FABDEM to the tidal
     frame: map the mangrove elevation spread [p2.5, p97.5] onto a habitable vertical band of height
     FRAC * MSTR, where MSTR = mean spring tidal range (data/tidal_datum.json, sourced + cited) and
     FRAC is the fraction of the spring range that mangrove zonation spans (base 0.5 = MSL..MHWS;
     sensitivity 0.75, 1.0). Tidal-frame elevation z_t = (elev - p2.5) * FRAC*MSTR / (p97.5 - p2.5),
     so the lowest mangroves sit at the survival floor z_t = 0 and the highest at z_t = FRAC*MSTR.
  2. Drowning under RSLR_eff: z_t < RSLR_eff (the rise exceeds a pixel's tidal-frame elevation
     capital). Macrotidal sites hold more capital per pixel and drown less; microtidal sites drown
     fast, reproducing "tidal range governs vulnerability, microtidal most vulnerable" (PMC9285630)
     from first principles rather than from the learned niche.
  3. Report, per site x scenario x accretion-bound: tidal drowned fraction and carbon-at-risk, the
     relative-niche drowned fraction (read back from o4o5_horizons.json), and the normalised exposure
     RSLR / MSTR. The agreement between the two independent methods is the validation.

ADDITIVE: writes NEW outputs/sdm/o4o5_tidal.json; reads but never overwrites existing outputs.
  python code/scripts/o4o5_tidal.py
"""
from __future__ import annotations
import glob, json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, rasterio, yaml
from rasterio.warp import reproject, Resampling

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove import params as PM                                              # noqa: E402
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
ACCR = 0.006            # m/yr Saintilan keep-up threshold (same as relative-niche squeeze)
CF = 0.47
BIO_REL, SOC_REL = 0.39, 0.10
FRAC_BASE = 0.5         # mangrove vertical band as fraction of spring tidal range (MSL..MHWS)
FRAC_SENS = [0.5, 0.75, 1.0]
PLO, PHI = 2.5, 97.5    # mangrove-elevation percentiles anchored to [floor, top of band]
BASE_YEAR = 2020


def _tidal_class(mstr):
    """data/tidal_datum.json _meta classification (microtidal <2 m, mesotidal 2-4 m, macrotidal >4 m), with 4.0 m
    counted as macrotidal as that file does (Kachchh 4.0 'macrotidal')."""
    return "microtidal" if mstr < 2 else ("mesotidal" if mstr < 4 else "macrotidal")


DIRECT_SAME_GRID = False   # params same_grid_read: direct (v4) -> read a raster already on the grid as is (F-088)


def _reproj(path, prof):
    dst = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    with rasterio.open(path) as s:
        if (DIRECT_SAME_GRID and s.transform == prof["transform"] and s.crs == prof["crs"]
                and (s.height, s.width) == (prof["height"], prof["width"])):
            return s.read(1).astype(np.float32)
        reproject(rasterio.band(s, 1), dst, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=s.transform, src_crs=s.crs, resampling=Resampling.bilinear)
    return dst


def _latest(patt):
    fs = sorted(glob.glob(str(ROOT / patt)))
    return fs[-1] if fs else None


def main():
    rs_yaml = yaml.safe_load(open(ROOT / "code/config/sites.yaml"))["sites"]
    tidal = json.loads((ROOT / "data/tidal_datum.json").read_text())["sites"]
    # Inputs are parameterised so the cross-check can be run on the same basis as the tables it is
    # compared against. BOTH axes must share one sea-level increment per site/scenario/year: the
    # tidal-frame axis uses --rslr directly, and the relative-niche axis is read from --horizons,
    # which must have been built with that same grid. Defaults reproduce the published file.
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--rslr", default="outputs/sdm/rslr_grid.json")
    _ap.add_argument("--horizons", default="outputs/sdm/o4o5_horizons.json")
    _ap.add_argument("--factors", default="outputs/sdm/agb_corrected.json")
    _ap.add_argument("--out", default="outputs/sdm/o4o5_tidal.json")
    _ap.add_argument("--carbon-tag", default="",
                     help="'' -> carbon_total_<site>_*.tif / agb_<site>_*.tif (published); 'v3' -> *_v3_<site>_*.tif")
    _ap.add_argument("--params", default=None,
                     help="versioned parameters (code/config/params_v4.yaml); omitted -> the built-in v3 values")
    _ap.add_argument("--agb-tag", default=None, help="tag of the AGB rasters; omitted -> same as --carbon-tag")
    _a, _ = _ap.parse_known_args()
    _ctag = f"{_a.carbon_tag}_" if _a.carbon_tag else ""
    _atag = _a.carbon_tag if _a.agb_tag is None else _a.agb_tag
    _atg = f"{_atag}_" if _atag else ""
    P = PM.load(_a.params)
    global DIRECT_SAME_GRID
    DIRECT_SAME_GRID = bool(P and P.same_grid_read == "direct")
    cfv = P.cf if P else CF
    rslr_all = json.loads((ROOT / _a.rslr).read_text())
    rslr_all.pop("_meta", None)
    _persite = all(k in rslr_all for k in SITES)          # per-site grid is keyed by site
    horizons = json.loads((ROOT / _a.horizons).read_text())["sites"]
    factors = json.loads((ROOT / _a.factors).read_text())["factors"]
    rslr_grid = rslr_all[SITES[0]] if _persite else rslr_all   # scenario/year keys, for the loops below

    out = {"method": {"frac_base": FRAC_BASE, "frac_sensitivity": FRAC_SENS, "plo": PLO, "phi": PHI,
                      "accr_m_per_yr": ACCR, "base_year": BASE_YEAR,
                      "note": "datum-referenced tidal-frame drowning; independent cross-check of the "
                              "relative-niche squeeze. MSTR from data/tidal_datum.json (sourced)."},
           "sites": {}}
    if P:
        out["method"].update({"params": _a.params, "params_version": P.version, "carbon_fraction": cfv,
                              "pixel_area": P.pixel_area, "agb_tag": _atag})
        if "sources" in P.raw:
            out["method"]["note"] = ("datum-referenced tidal-frame drowning; independent cross-check of the "
                                     "relative-niche squeeze. MSTR from the params file (sources listed there).")
    for site in SITES:
        ef = _latest(f"outputs/extent/extent_{site}_2025.tif") or _latest(f"outputs/extent/extent_{site}_*.tif")
        cf = _latest(f"outputs/carbon/carbon_total_{_ctag}{site}_*.tif")
        af = _latest(f"outputs/carbon/agb_{_atg}{site}_*.tif")
        ff = ROOT / f"data/raw/fabdem_{site}.tif"
        if not (ef and cf and af and ff.exists() and site in tidal):
            print(f"{site}: skip (missing inputs or tidal datum)"); continue
        with rasterio.open(ef) as e:
            ext = e.read(1); prof = e.profile
        elev = _reproj(ff, prof); ctot = _reproj(cf, prof); agb = _reproj(af, prof)
        Rs = P.rho(site) if P else float(rs_yaml[site]["root_to_shoot"]); fac = float(factors[site]["x"])
        bioC = cfv * (1 + Rs) * agb
        soc = np.clip(ctot - bioC, 0, None)
        px_ha = P.px_ha(prof) if P else (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
        man = np.isfinite(elev) & np.isfinite(ext) & (ext == 1)
        ev = elev[man]; bioC_m = bioC[man]; soc_m = soc[man]
        fillv = None                                  # F-087: mask of soil-filled pixels (v4 fill sites)
        if P and P.fills(site):
            gapf = ROOT / f"outputs/carbon/soc_filled_{_ctag}{site}_2025.tif"
            if not gapf.exists():
                raise SystemExit(f"{site}: {gapf} not found (the params fill this site)")
            fillv = _reproj(gapf, prof)
        fill_m = (fillv[man] > 0.5) if fillv is not None else None
        p_lo, p_hi = np.percentile(ev, [PLO, PHI]); spread = max(p_hi - p_lo, 1e-6)
        MSTR = P.mstr(site) if P else float(tidal[site]["mstr_m"])
        if P and "sources" in P.raw:            # v4: class and source follow the params value, not the v3 file
            tidal[site] = {"mstr_m": MSTR, "class": _tidal_class(MSTR),
                           "source": P.raw["sources"]["mstr"][site]["note"]}
        # calibrate to tidal frame at base FRAC
        def z_tidal(frac):
            return (ev - p_lo) * (frac * MSTR) / spread    # metres above survival floor
        print(f"{site}: mangrove_px={man.sum()} FABDEM[p{PLO},p{PHI}]=[{p_lo:.2f},{p_hi:.2f}] "
              f"spread={spread:.2f} MSTR={MSTR:.2f} class={tidal[site].get('class','')}")
        rec = {"Rs": Rs, "factor": fac, "mangrove_px": int(man.sum()), "MSTR_m": MSTR,
               "tidal_class": tidal[site].get("class", ""), "fabdem_spread_m": round(spread, 3),
               "source": tidal[site].get("source", ""), "grid": {}}
        site_grid = rslr_all[site] if _persite else rslr_all
        for scen, yrmap in site_grid.items():
            rec["grid"][scen] = {}
            for yr_s, r in sorted(yrmap.items(), key=lambda kv: int(kv[0])):
                yr = int(yr_s); years = yr - BASE_YEAR
                cell = {"rslr": round(r, 3), "rslr_over_mstr": round(r / MSTR, 3)}
                for tag, reff in (("noaccr", r), ("accr", max(0.0, r - ACCR * years))):
                    sub = {}
                    for frac in FRAC_SENS:
                        zt = z_tidal(frac)
                        drowned = zt < reff
                        key = f"frac{frac}"
                        d = {"drowned_frac": round(float(drowned.mean()), 4)}
                        if frac == FRAC_BASE:
                            bio = float(np.nansum(bioC_m[drowned]) * px_ha / 1e6)
                            so = float(np.nansum(soc_m[drowned]) * px_ha / 1e6)
                            bio_corr = bio * fac
                            d.update({"biomass_corr_MtC": round(bio_corr, 4), "soc_MtC": round(so, 4),
                                      "total_corr_MtC": round(bio_corr + so, 4),
                                      "total_raw_MtC": round(bio + so, 4)})
                            if P and P.soc_gap_fill != "none":
                                d["soc_filled_MtC"] = (round(float(np.nansum(soc_m[drowned & fill_m]) * px_ha / 1e6), 4)
                                                       if fill_m is not None else 0.0)
                        sub[key] = d
                    cell[tag] = sub
                # relative-niche reference (from o4o5_horizons.json, same grid)
                try:
                    hz = horizons[site]["grid"][scen][yr_s]
                    cell["niche_drowned_frac"] = {"noaccr": hz["noaccr"]["drowned_frac"],
                                                  "accr": hz["accr"]["drowned_frac"]}
                except KeyError:
                    pass
                rec["grid"][scen][yr_s] = cell
        out["sites"][site] = rec
        # quick per-site agreement print at ssp585_2100 base frac
        try:
            c = rec["grid"]["ssp585"]["2100"]
            print(f"   ssp585_2100: tidal_drowned(base)={c['noaccr'][f'frac{FRAC_BASE}']['drowned_frac']*100:.1f}% "
                  f"niche={c['niche_drowned_frac']['noaccr']*100:.1f}%  RSLR/MSTR={c['rslr_over_mstr']:.2f}")
        except KeyError:
            pass

    # national tidal carbon-at-risk (base frac) + method-agreement summary
    nat = {}
    for scen in rslr_grid:
        nat[scen] = {}
        for yr_s in rslr_grid[scen]:
            nat[scen][yr_s] = {}
            for tag in ("noaccr", "accr"):
                tot = sum(out["sites"][s]["grid"][scen][yr_s][tag][f"frac{FRAC_BASE}"].get("total_corr_MtC", 0.0)
                          for s in out["sites"])
                nat[scen][yr_s][tag] = round(tot, 3)
    out["national_tidal_corr_MtC"] = nat

    # agreement: correlation of tidal vs niche drowned fraction across all site x scenario x year cells
    xs, ys = [], []
    for s in out["sites"]:
        for scen in out["sites"][s]["grid"]:
            for yr_s, c in out["sites"][s]["grid"][scen].items():
                if "niche_drowned_frac" in c:
                    xs.append(c["noaccr"][f"frac{FRAC_BASE}"]["drowned_frac"])
                    ys.append(c["niche_drowned_frac"]["noaccr"])
    if len(xs) > 2:
        xs, ys = np.array(xs), np.array(ys)
        r = float(np.corrcoef(xs, ys)[0, 1])
        out["method_agreement"] = {"n_cells": len(xs), "pearson_r_tidal_vs_niche": round(r, 3),
                                   "mean_abs_diff_frac": round(float(np.mean(np.abs(xs - ys))), 4)}
        print(f"\nMETHOD AGREEMENT: n={len(xs)} cells  Pearson r(tidal, niche)={r:.3f}  "
              f"mean|Δfrac|={np.mean(np.abs(xs-ys)):.3f}")
    (ROOT / _a.out).write_text(json.dumps(out, indent=2))
    print("\nNATIONAL tidal carbon-at-risk (corrected, base frac) MtC by scenario x year:")
    for scen in nat:
        row = " ".join(f"{yr}:{nat[scen][yr]['noaccr']:.2f}" for yr in sorted(nat[scen], key=int))
        print(f"  {scen}: {row}")
    print(f"saved -> {_a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

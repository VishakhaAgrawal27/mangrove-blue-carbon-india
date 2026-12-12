"""O4/O5 EXTENSION: carbon-at-risk over the full SSP x horizon grid (continuous risk-over-time).

ADDITIVE — writes NEW file outputs/sdm/o4o5_horizons.json; does NOT touch existing o4o5_bounds.json or
projections_sdm rasters. Reuses the validated relative-niche SLR-squeeze from o4o5_bounds.py: per site, a
3-member tree ensemble (RF+ET+GBM) on [elevation, distance-to-water] predicts occurrence on the mangrove
pixels; a pixel drowns when suitable now but not under elevation shifted by the effective RSLR. For each
(scenario, year) the RSLR is read from outputs/sdm/rslr_grid.json (produced by rslr_grid.py). Reports, per
site and nationally, drowned fraction, carbon-at-risk (raw-floor + field-corrected), biomass/soil split, and
the accretion-bounded pair (no-accretion RSLR_eff=RSLR ; accretion RSLR_eff=max(0,RSLR-0.006*years)).

  python code/scripts/o4o5_horizons.py
"""
from __future__ import annotations
import sys, glob, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, rasterio, yaml
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove import params as PM                                              # noqa: E402
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
ACCR = 0.006      # m/yr keep-up threshold (Saintilan)
CF = 0.47
BIO_REL, SOC_REL = 0.39, 0.10
BASE_YEAR = 2020  # RSLR is rise relative to the 2015-2020 baseline used throughout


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
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--rslr", default="outputs/sdm/rslr_grid.json",
                     help="single-basin grid {scenario:{year:m}} or a per-site grid {site:{scenario:{year:m}}}")
    _ap.add_argument("--factors", default="outputs/sdm/agb_corrected.json")
    _ap.add_argument("--out", default="outputs/sdm/o4o5_horizons.json")
    _ap.add_argument("--sites", default="",
                     help="comma-separated subset, for targeted re-checks. NOTE: the RNG stream is "
                          "shared across sites, so a subset does NOT reproduce a full run's draws.")
    _ap.add_argument("--ensemble", action="store_true",
                     help="use the six AUC-weighted members behind Table 5/6 instead of the "
                          "original three-model mean")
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
    cfv, bio_rel = (P.cf, P.bio_rel) if P else (CF, BIO_REL)
    soc_mode = P.soc_unc["mode"] if P else "relative"
    soc_rel = (P.soc_rel if P else SOC_REL) if soc_mode == "relative" else None
    globals()["_a"] = _a
    rslr_all = json.loads((ROOT / _a.rslr).read_text())
    rslr_meta = rslr_all.pop("_meta", None)
    # per-site grid if the top level keys are sites; otherwise the same grid for every site
    _persite = all(k in rslr_all for k in SITES)
    rslr_grid = rslr_all[SITES[0]] if _persite else rslr_all
    factors = json.loads((ROOT / _a.factors).read_text())["factors"]
    rng = np.random.default_rng(0)
    out = {"method": {"accr_m_per_yr": ACCR, "bio_rel_unc": bio_rel, "soc_rel_unc": soc_rel,
                      "base_year": BASE_YEAR, "note": "additive horizon grid; squeeze identical to o4o5_bounds"},
           "rslr_grid": rslr_grid, "rslr_meta": rslr_meta, "sites": {}}
    if P:
        out["method"].update({"params": _a.params, "params_version": P.version, "carbon_fraction": cfv,
                              "soc_unc_mode": soc_mode, "pixel_area": P.pixel_area, "agb_tag": _atag})
    _sel = [x for x in _a.sites.split(",") if x] or SITES
    for site in SITES:
        if site not in _sel:
            continue
        ef = _latest(f"outputs/extent/extent_{site}_2025.tif")
        cf = _latest(f"outputs/carbon/carbon_total_{_ctag}{site}_*.tif")
        af = _latest(f"outputs/carbon/agb_{_atg}{site}_*.tif")
        ff = ROOT / f"data/raw/fabdem_{site}.tif"
        if not (ef and cf and af and ff.exists()):
            if P:
                raise SystemExit(f"{site}: missing inputs (extent {ef}, carbon {cf}, agb {af}, fabdem {ff.exists()})")
            print(f"{site}: skip (missing inputs)"); continue
        with rasterio.open(ef) as e:
            ext = e.read(1); prof = e.profile; H, W = ext.shape
        elev = _reproj(ff, prof); ctot = _reproj(cf, prof); agb = _reproj(af, prof)
        Rs = P.rho(site) if P else float(rs_yaml[site]["root_to_shoot"]); fac = float(factors[site]["x"])
        bioC = cfv * (1 + Rs) * agb
        soc = np.clip(ctot - bioC, 0, None)
        px_ha = P.px_ha(prof) if P else (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
        if soc_mode == "maxwell_pi95":
            sdf = ROOT / f"outputs/carbon/soc_sd_{_ctag}{site}_2025.tif"
            if not sdf.exists():
                raise SystemExit(f"{site}: {sdf} not found (params ask for the Maxwell SD layer)")
            sd = _reproj(sdf, prof)
        fillv = None                                  # F-087: mask of soil-filled pixels (v4 fill sites)
        if P and P.fills(site):
            gapf = ROOT / f"outputs/carbon/soc_filled_{_ctag}{site}_2025.tif"
            if not gapf.exists():
                raise SystemExit(f"{site}: {gapf} not found (the params fill this site)")
            fillv = _reproj(gapf, prof)
        dist = ndimage.distance_transform_edt(~(np.isfinite(elev) & (elev < 1.0))).astype(np.float32)
        valid = np.isfinite(elev) & np.isfinite(ext) & (ext >= 0)
        pres = valid & (ext == 1); absc = valid & (ext == 0)

        # One draw per class per site, so the shared RNG advances in step with
        # o4o5_bounds_v2.py (same seed, same SITES order, same two draws). Sampling twice here --
        # once at 40k and again at 25k inside the ensemble branch -- desynchronised the stream and
        # left the Sundarbans disagreeing with Table 6 by 0.40 Mt C.
        nper = 25000 if _a.ensemble else 40000
        def samp(m, n=nper):
            i = np.flatnonzero(m); return i[rng.choice(len(i), min(n, len(i)), replace=False)]
        tr = np.concatenate([samp(pres), samp(absc)])
        y = np.concatenate([np.ones(min(nper, int(pres.sum()))), np.zeros(min(nper, int(absc.sum())))])
        Xtr = np.column_stack([elev.ravel()[tr], dist.ravel()[tr]])
        # Model basis MUST match the one behind Table 5/Table 6, or the trajectory endpoints cannot
        # reconcile with the tables. --ensemble uses the same six AUC-weighted members as
        # o4o5_bounds_v2 --mode corrected; the default keeps the original three-model mean.
        if _a.ensemble:
            # Match Tables 5 and 6 exactly: same six AUC-weighted members AND the same 25,000
            # samples per class. The 40,000 used above would fit different models and leave the
            # trajectory endpoints disagreeing with the tables by a smaller but still visible margin.
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from sdm_pivot import members as _members
            w = json.loads((ROOT / f"outputs/sdm/sdm_projection_v2_{site}.json").read_text())["members_kept"]
            M = _members()
            mods = [(M[k]().fit(Xtr, y), float(w[k])) for k in w]
        else:
            mods = [(RandomForestClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y), 1.0),
                    (ExtraTreesClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y), 1.0),
                    (GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0).fit(Xtr, y), 1.0)]
        mflat = np.flatnonzero(valid.ravel() & (ext.ravel() == 1))
        ev = elev.ravel()[mflat]; dv = dist.ravel()[mflat]
        bioC_m = bioC.ravel()[mflat]; soc_m = soc.ravel()[mflat]
        sd_m = sd.ravel()[mflat] if soc_mode == "maxwell_pi95" else None
        fill_m = (fillv.ravel()[mflat] > 0.5) if fillv is not None else None

        def suit(eshift, chunk=2_000_000):
            # Predict in chunks. The ensemble includes a GAM, whose spline basis is dense in the
            # number of rows, so scoring all ~28.7M Sundarbans pixels in one call exhausts memory
            # (this OOM-killed a 12 GB job). Chunking bounds peak memory independently of the model.
            out_p = np.empty(len(ev), dtype=np.float32)
            for k in range(0, len(ev), chunk):
                sl = slice(k, k + chunk)
                Xc = np.column_stack([ev[sl] - eshift, dv[sl]])
                num = np.zeros(Xc.shape[0]); den = 0.0
                for m, wt in mods:
                    num += wt * m.predict_proba(Xc)[:, 1]; den += wt
                out_p[sl] = (num / den).astype(np.float32)
            return out_p >= 0.5
        cur = suit(0.0)
        print(f"{site}: mangrove_px={len(mflat)} suitable_now={int(cur.sum())} Rs={Rs} fac={fac:.2f}")
        rec = {"Rs": Rs, "factor": fac, "mangrove_px": int(len(mflat)), "grid": {}}
        if P:
            rec["px_ha"] = px_ha
        site_grid = rslr_all[site] if _persite else rslr_grid
        for scen, yrmap in site_grid.items():
            rec["grid"][scen] = {}
            for yr_s, r in sorted(yrmap.items(), key=lambda kv: int(kv[0])):
                yr = int(yr_s); years = yr - BASE_YEAR
                cell = {}
                for tag, reff in (("noaccr", r), ("accr", max(0.0, r - ACCR * years))):
                    drowned = cur & (~suit(reff))
                    bio = float(np.nansum(bioC_m[drowned]) * px_ha / 1e6)
                    so = float(np.nansum(soc_m[drowned]) * px_ha / 1e6)
                    bio_corr = bio * fac
                    tot_raw = bio + so; tot_corr = bio_corr + so
                    if soc_mode == "maxwell_pi95":   # per-pixel SD summed over drowned pixels (full correlation)
                        so_sd = float(np.nansum(sd_m[drowned]) * px_ha / 1e6)
                    else:
                        so_sd = soc_rel * so
                    ci = float(np.sqrt((bio_rel * bio_corr) ** 2 + so_sd ** 2))
                    cell[tag] = {"rslr": round(r, 3), "rslr_eff": round(reff, 3),
                                 "drowned_px": int(drowned.sum()),
                                 "drowned_frac": round(float(drowned.sum() / max(len(mflat), 1)), 4),
                                 "biomass_raw_MtC": round(bio, 4), "biomass_corr_MtC": round(bio_corr, 4),
                                 "soc_MtC": round(so, 4), "total_raw_MtC": round(tot_raw, 4),
                                 "total_corr_MtC": round(tot_corr, 4), "ci_MtC": round(ci, 4)}
                    if soc_mode == "maxwell_pi95":
                        cell[tag]["soc_sd_MtC"] = round(so_sd, 4)
                    if P and P.soc_gap_fill != "none":   # soil on filled pixels; lower bound = total - this
                        cell[tag]["soc_filled_MtC"] = (round(float(np.nansum(soc_m[drowned & fill_m]) * px_ha / 1e6), 4)
                                                       if fill_m is not None else 0.0)
                rec["grid"][scen][yr_s] = cell
                print(f"   {scen} {yr}: RSLR={r:.2f} noaccr_tot_corr={cell['noaccr']['total_corr_MtC']:.3f} "
                      f"accr={cell['accr']['total_corr_MtC']:.3f} drowned={cell['noaccr']['drowned_frac']*100:.1f}%")
        out["sites"][site] = rec
    # national totals per (scenario, year, tag)
    nat = {}
    for scen in rslr_grid:
        nat[scen] = {}
        for yr_s in rslr_grid[scen]:
            nat[scen][yr_s] = {}
            for tag in ("noaccr", "accr"):
                for key in ("total_raw_MtC", "total_corr_MtC", "soc_MtC", "biomass_corr_MtC"):
                    nat[scen][yr_s].setdefault(tag, {})[key] = round(sum(
                        out["sites"][s]["grid"][scen][yr_s][tag][key] for s in out["sites"]
                        if scen in out["sites"][s]["grid"] and yr_s in out["sites"][s]["grid"][scen]), 3)
    out["national"] = nat
    (ROOT / _a.out).write_text(json.dumps(out, indent=2))
    print("\nNATIONAL carbon-at-risk (no-accretion, corrected) MtC by scenario x year:")
    for scen in nat:
        row = " ".join(f"{yr}:{nat[scen][yr]['noaccr']['total_corr_MtC']:.2f}" for yr in sorted(nat[scen], key=int))
        print(f"  {scen}: {row}")
    print("saved -> outputs/sdm/o4o5_horizons.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

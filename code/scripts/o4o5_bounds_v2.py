#!/usr/bin/env python
"""O5 CORRECTION — carbon at risk recomputed with a single, declared projection model.

Three defects motivate this script:
  (1) `o4o5_bounds.py` projects with a PLAIN UNWEIGHTED MEAN of only THREE tree models
      (RF/ExtraTrees/GBM) fitted on 40k samples/class, while `sdm_pivot.py` projects Table 5 with a
      SINGLE best member on 25k/class, and the manuscript defines a SIX-member AUC-weighted ensemble.
      Table 5 and Table 6 are therefore not mutually consistent.
  (2) Relative sea-level rise is a single Sundarbans value applied to every site.
  (3) The manuscript's ensemble equation was never implemented.

Modes:
  --mode legacy    : 3-tree unweighted mean + uniform R_s  -> must reproduce o4o5_bounds.json
  --mode corrected : 6-member AUC-weighted ensemble + per-site R_s (the manuscript's equation)

Writes outputs/sdm/o4o5_bounds_v2_<mode>.json. Never overwrites the published o4o5_bounds.json.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, rasterio, yaml
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sdm_projection_v2 import site_vlm, ocean_terms, rslr_for, ANCHOR
from sdm_pivot import members
from mangrove import params as PM

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
ACCR = 0.006
CF = 0.47
BIO_REL, SOC_REL = 0.39, 0.10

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
    fs = sorted(glob.glob(str(ROOT / patt)));  return fs[-1] if fs else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["legacy", "corrected"], default="corrected")
    ap.add_argument("--anchors-json", default=None, help="basin R_s grid replacing the published anchors")
    ap.add_argument("--carbon-tag", default="", help="'' -> carbon_total_<site>_*.tif; 'v3' -> *_v3_<site>_*.tif")
    ap.add_argument("--out", default=None, help="default outputs/sdm/o4o5_bounds_v2_<mode>.json")
    ap.add_argument("--rslr-persite-json", default=None,
                    help="per-site R_s grid read directly in corrected mode (e.g. rslr_grid_owncell_v3.json)")
    ap.add_argument("--params", default=None,
                    help="versioned parameters (code/config/params_v4.yaml); omitted -> the built-in v3 values")
    ap.add_argument("--agb-tag", default=None, help="tag of the AGB rasters; omitted -> same as --carbon-tag")
    a = ap.parse_args()
    P = PM.load(a.params)
    global DIRECT_SAME_GRID
    DIRECT_SAME_GRID = bool(P and P.same_grid_read == "direct")
    cfv, bio_rel = (P.cf, P.bio_rel) if P else (CF, BIO_REL)
    soc_mode = P.soc_unc["mode"] if P else "relative"
    soc_rel = (P.soc_rel if P else SOC_REL) if soc_mode == "relative" else None
    import sdm_projection_v2 as SP
    if a.anchors_json:
        SP.set_anchors(a.anchors_json)               # mutates the ANCHOR dict imported above
    if a.rslr_persite_json:
        SP.set_persite(a.rslr_persite_json)          # rslr_for (imported from SP) reads SP.PERSITE at call time
    ctag = f"{a.carbon_tag}_" if a.carbon_tag else ""
    atag = a.carbon_tag if a.agb_tag is None else a.agb_tag
    atg = f"{atag}_" if atag else ""
    rs_yaml = yaml.safe_load(open(ROOT / "code/config/sites.yaml"))["sites"]
    vlm = {s: P.vlm(s) for s in SITES} if P else site_vlm(); ocean = ocean_terms(vlm)
    rng = np.random.default_rng(0)
    out = {"mode": a.mode, "method": {"accr_m_per_yr": ACCR, "bio_rel_unc": bio_rel,
           "soc_rel_unc": soc_rel, "ocean_term_m": ocean, "rslr_persite_source": SP.PERSITE_SOURCE}, "sites": {}}
    if P:
        out["method"].update({"params": a.params, "params_version": P.version, "carbon_fraction": cfv,
                              "soc_unc_mode": soc_mode, "pixel_area": P.pixel_area, "agb_tag": atag})
    for site in SITES:
        ef = _latest(f"outputs/extent/extent_{site}_2025.tif") or _latest(f"outputs/extent/extent_{site}_*.tif")
        cf = _latest(f"outputs/carbon/carbon_total_{ctag}{site}_*.tif")
        af = _latest(f"outputs/carbon/agb_{atg}{site}_*.tif")
        if not (cf and af):
            raise SystemExit(f"{site}: carbon/AGB rasters with tags '{a.carbon_tag}'/'{atag}' not found")
        ff = ROOT / f"data/raw/fabdem_{site}.tif"
        if not (ef and cf and af and ff.exists()):
            print(f"{site}: skip (missing inputs)", flush=True); continue
        with rasterio.open(ef) as e:
            ext = e.read(1); prof = e.profile
        elev = _reproj(ff, prof); ctot = _reproj(cf, prof); agb = _reproj(af, prof)
        Rs_shoot = P.rho(site) if P else float(rs_yaml[site]["root_to_shoot"])
        bioC = cfv * (1 + Rs_shoot) * agb
        soc = np.clip(ctot - bioC, 0, None)
        px_ha = P.px_ha(prof) if P else (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
        if soc_mode == "maxwell_pi95":
            sdf = ROOT / f"outputs/carbon/soc_sd_{ctag}{site}_2025.tif"
            if not sdf.exists():
                raise SystemExit(f"{site}: {sdf} not found (params ask for the Maxwell SD layer)")
            sd = _reproj(sdf, prof)
        fillv = None                                  # F-087: mask of soil-filled pixels (v4 fill sites)
        if P and P.fills(site):
            gapf = ROOT / f"outputs/carbon/soc_filled_{ctag}{site}_2025.tif"
            if not gapf.exists():
                raise SystemExit(f"{site}: {gapf} not found (the params fill this site)")
            fillv = _reproj(gapf, prof)
        dist = ndimage.distance_transform_edt(~(np.isfinite(elev) & (elev < 1.0))).astype(np.float32)
        valid = np.isfinite(elev) & np.isfinite(ext) & (ext >= 0)
        pres = valid & (ext == 1); absc = valid & (ext == 0)

        if a.mode == "legacy":
            nper = 40000
            def samp(m, n=nper):
                i = np.flatnonzero(m); return i[rng.choice(len(i), min(n, len(i)), replace=False)]
            tr = np.concatenate([samp(pres), samp(absc)])
            y = np.concatenate([np.ones(min(nper, int(pres.sum()))), np.zeros(min(nper, int(absc.sum())))])
            Xtr = np.column_stack([elev.ravel()[tr], dist.ravel()[tr]])
            mods = [(RandomForestClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y), 1.0),
                    (ExtraTreesClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y), 1.0),
                    (GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0).fit(Xtr, y), 1.0)]
            R = {s: r for s, (r, dt) in ANCHOR.items()}
        else:
            # SAME model as the corrected Table 5: 6 members, AUC-weighted, 25k/class, AUCs from the CV run
            w = json.load(open(ROOT / f"outputs/sdm/sdm_projection_v2_{site}.json"))["members_kept"]
            nper = 25000
            def samp(m, n=nper):
                i = np.flatnonzero(m); return i[rng.choice(len(i), min(n, len(i)), replace=False)]
            tr = np.concatenate([samp(pres), samp(absc)])
            y = np.concatenate([np.ones(min(nper, int(pres.sum()))), np.zeros(min(nper, int(absc.sum())))])
            Xtr = np.column_stack([elev.ravel()[tr], dist.ravel()[tr]])
            M = members()
            mods = [(M[k]().fit(Xtr, y), float(w[k])) for k in w]
            R = rslr_for(site, "persite", vlm, ocean)

        mflat = np.flatnonzero(valid.ravel() & (ext.ravel() == 1))
        ev = elev.ravel()[mflat]; dv = dist.ravel()[mflat]
        def suit(eshift):
            Xc = np.column_stack([ev - eshift, dv])
            num = np.zeros(len(Xc)); den = 0.0
            for m, wt in mods:
                num += wt * m.predict_proba(Xc)[:, 1]; den += wt
            return num / den
        cur = suit(0.0) >= 0.5
        bioC_m = bioC.ravel()[mflat]; soc_m = soc.ravel()[mflat]
        sd_m = sd.ravel()[mflat] if soc_mode == "maxwell_pi95" else None
        fill_m = (fillv.ravel()[mflat] > 0.5) if fillv is not None else None
        print(f"{site}: mangrove_px={len(mflat)} suitable_now={int(cur.sum())} "
              f"n_models={len(mods)} R_s(2100)={R['ssp585_2100']:.3f}", flush=True)
        out["sites"][site] = {"root_to_shoot": Rs_shoot, "mangrove_px": int(len(mflat)),
                              "rslr_used_m": R, "scenarios": {}}
        if P:
            out["sites"][site]["px_ha"] = px_ha
        for ssp, (r_pub, yrs) in ANCHOR.items():
            r = R[ssp]; res = {}
            for tag, reff in (("noaccr", r), ("accr", max(0.0, r - ACCR * yrs))):
                drowned = cur & (suit(reff) < 0.5)
                bio = float(np.nansum(bioC_m[drowned]) * px_ha / 1e6)
                so = float(np.nansum(soc_m[drowned]) * px_ha / 1e6)
                tot = bio + so
                if soc_mode == "maxwell_pi95":      # per-pixel SD summed over drowned pixels (full correlation)
                    so_sd = float(np.nansum(sd_m[drowned]) * px_ha / 1e6)
                else:
                    so_sd = soc_rel * so
                ci = float(np.sqrt((bio_rel * bio) ** 2 + so_sd ** 2))
                res[tag] = {"rslr_eff": round(reff, 3), "drowned_px": int(drowned.sum()),
                            "carbon_at_risk_MtC": round(tot, 4), "biomass_at_risk_MtC": round(bio, 4),
                            "soc_at_risk_MtC": round(so, 4), "ci_MtC": round(ci, 4)}
                if soc_mode == "maxwell_pi95":
                    res[tag]["soc_sd_MtC"] = round(so_sd, 4)
                if P and P.soc_gap_fill != "none":     # soil on filled pixels; lower bound = total - this
                    res[tag]["soc_filled_MtC"] = (round(float(np.nansum(soc_m[drowned & fill_m]) * px_ha / 1e6), 4)
                                                  if fill_m is not None else 0.0)
            out["sites"][site]["scenarios"][ssp] = res
            print(f"   {ssp:13s} noaccr={res['noaccr']['carbon_at_risk_MtC']:7.3f}+/-{res['noaccr']['ci_MtC']:.3f}"
                  f"  accr={res['accr']['carbon_at_risk_MtC']:7.3f}", flush=True)
    nat = {}
    for ssp in ANCHOR:
        nat[ssp] = {t: round(sum(out["sites"][s]["scenarios"][ssp][t]["carbon_at_risk_MtC"]
                                 for s in out["sites"]), 3) for t in ("noaccr", "accr")}
    out["national_MtC_range"] = nat
    print("\nNATIONAL (raw-lidar basis):", json.dumps(nat), flush=True)
    out["anchors"] = {k: v[0] for k, v in ANCHOR.items()}; out["carbon_tag"] = a.carbon_tag
    op = Path(a.out) if a.out else ROOT / f"outputs/sdm/o4o5_bounds_v2_{a.mode}.json"
    (op if op.is_absolute() else ROOT / op).write_text(json.dumps(out, indent=2))
    print(f"saved -> {op}", flush=True)

if __name__ == "__main__":
    main()

"""O4 accretion bounds + O5 carbon-at-risk decomposition & uncertainty (review §16, §18).

O4 (§18.2): the SLR-squeeze is reported as a BOUNDED PAIR rather than a single value, because the
literature genuinely splits between Saintilan 2020 (threshold drowning, no accretion) and Schuerch 2018
(accretion/sediment supply can keep pace). Per the §18 resolution (anchor to IPCC AR6), we report:
  - no-accretion (Saintilan FLOOR of survival = UPPER loss): RSLR_eff = RSLR
  - accretion    (Schuerch  UPPER of survival = LOWER loss): RSLR_eff = max(0, RSLR - 6mm/yr * years)
    (mangroves accrete up to the ~6 mm/yr Saintilan keep-up threshold)

O5 (§16): for each bound, decompose carbon-at-risk into BIOMASS-at-risk (prompt loss = 0.47*(1+Rs)*AGB)
and SOC-at-risk (C_total - biomass; soil C may persist after drowning -> reported separately), and
attach an analytic UNCERTAINTY band (biomass ~39% GEDI calibrated rel-error §15.2; SOC +/-10% Maxwell;
combined in quadrature).

Drowning is predicted at MANGROVE PIXELS ONLY (ext==1) with the validated tree ensemble (RF+ET+GBM on
elevation+dist), so no full-grid rerun is needed. Writes outputs/sdm/o4o5_bounds.json.
  python scripts/o4o5_bounds.py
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
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
RSLR = {"ssp126_2050": (0.27, 30), "ssp245_2050": (0.23, 30),
        "ssp585_2050": (0.24, 30), "ssp585_2100": (0.80, 80)}
ACCR = 0.006  # m/yr Saintilan keep-up threshold
CF = 0.47     # IPCC carbon fraction
BIO_REL, SOC_REL = 0.39, 0.10  # relative uncertainties (§15.2 calibrated GEDI; Maxwell SOC)


def _reproj(path, prof):
    dst = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), dst, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=s.transform, src_crs=s.crs, resampling=Resampling.bilinear)
    return dst


def _latest(patt):
    fs = sorted(glob.glob(str(ROOT / patt)))
    return fs[-1] if fs else None


def main():
    rs_yaml = yaml.safe_load(open(ROOT / "code/config/sites.yaml"))["sites"]
    rng = np.random.default_rng(0)
    out = {"method": {"accr_m_per_yr": ACCR, "bio_rel_unc": BIO_REL, "soc_rel_unc": SOC_REL},
           "sites": {}}
    for site in SITES:
        ef = _latest(f"outputs/extent/extent_{site}_2025.tif") or _latest(f"outputs/extent/extent_{site}_*.tif")
        cf = _latest(f"outputs/carbon/carbon_total_{site}_*.tif")
        af = _latest(f"outputs/carbon/agb_{site}_*.tif")
        ff = ROOT / f"data/raw/fabdem_{site}.tif"
        if not (ef and cf and af and ff.exists()):
            print(f"{site}: skip (missing inputs)"); continue
        with rasterio.open(ef) as e:
            ext = e.read(1); prof = e.profile; H, W = ext.shape
        elev = _reproj(ff, prof)
        ctot = _reproj(cf, prof); agb = _reproj(af, prof)
        Rs = float(rs_yaml[site]["root_to_shoot"])
        bioC = CF * (1 + Rs) * agb                 # MgC/ha
        soc = np.clip(ctot - bioC, 0, None)        # MgC/ha (soil remainder)
        px_ha = (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
        dist = ndimage.distance_transform_edt(~(np.isfinite(elev) & (elev < 1.0))).astype(np.float32)
        valid = np.isfinite(elev) & np.isfinite(ext) & (ext >= 0)
        pres = valid & (ext == 1); absc = valid & (ext == 0)

        def samp(m, n=40000):
            i = np.flatnonzero(m); return i[rng.choice(len(i), min(n, len(i)), replace=False)]
        tr = np.concatenate([samp(pres), samp(absc)])
        y = np.concatenate([np.ones(min(40000, int(pres.sum()))), np.zeros(min(40000, int(absc.sum())))])
        Xtr = np.column_stack([elev.ravel()[tr], dist.ravel()[tr]])
        mods = [RandomForestClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y),
                ExtraTreesClassifier(200, max_depth=14, n_jobs=8, random_state=0).fit(Xtr, y),
                GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0).fit(Xtr, y)]
        # mangrove pixels only
        mflat = np.flatnonzero(valid.ravel() & (ext.ravel() == 1))
        ev = elev.ravel()[mflat]; dv = dist.ravel()[mflat]

        def suit(eshift):
            Xc = np.column_stack([ev - eshift, dv])
            return np.mean([m.predict_proba(Xc)[:, 1] for m in mods], axis=0)
        cur = suit(0.0) >= 0.5
        bioC_m = bioC.ravel()[mflat]; soc_m = soc.ravel()[mflat]
        print(f"{site}: mangrove_px={len(mflat)} suitable_now={int(cur.sum())} Rs={Rs} px_ha={px_ha:.4f}")
        out["sites"][site] = {"Rs": Rs, "mangrove_px": int(len(mflat)), "scenarios": {}}
        for ssp, (r, yrs) in RSLR.items():
            res = {}
            for tag, reff in (("noaccr", r), ("accr", max(0.0, r - ACCR * yrs))):
                drowned = cur & (suit(reff) < 0.5)
                bio = float(np.nansum(bioC_m[drowned]) * px_ha / 1e6)
                so = float(np.nansum(soc_m[drowned]) * px_ha / 1e6)
                tot = bio + so
                ci = float(np.sqrt((BIO_REL * bio) ** 2 + (SOC_REL * so) ** 2))
                res[tag] = {"rslr_eff": round(reff, 3), "drowned_px": int(drowned.sum()),
                            "carbon_at_risk_MtC": round(tot, 4), "biomass_at_risk_MtC": round(bio, 4),
                            "soc_at_risk_MtC": round(so, 4), "ci_MtC": round(ci, 4)}
            out["sites"][site]["scenarios"][ssp] = res
            print(f"   {ssp:13s} noaccr={res['noaccr']['carbon_at_risk_MtC']:.3f}±{res['noaccr']['ci_MtC']:.3f} "
                  f"(bio {res['noaccr']['biomass_at_risk_MtC']:.3f}/soc {res['noaccr']['soc_at_risk_MtC']:.3f}) "
                  f"| accr={res['accr']['carbon_at_risk_MtC']:.3f} (RSLR_eff={res['accr']['rslr_eff']})")
    # national totals (bounded range)
    nat = {}
    for ssp in RSLR:
        for tag in ("noaccr", "accr"):
            nat.setdefault(ssp, {})[tag] = round(sum(
                out["sites"][s]["scenarios"][ssp][tag]["carbon_at_risk_MtC"] for s in out["sites"]), 3)
    out["national_MtC_range"] = nat
    (ROOT / "outputs/sdm/o4o5_bounds.json").write_text(json.dumps(out, indent=2))
    print("\nNATIONAL carbon-at-risk RANGE [accr..noaccr] MtC:")
    for ssp, d in nat.items():
        print(f"  {ssp:13s}: {d['accr']:.2f} .. {d['noaccr']:.2f}")
    print("saved -> outputs/sdm/o4o5_bounds.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

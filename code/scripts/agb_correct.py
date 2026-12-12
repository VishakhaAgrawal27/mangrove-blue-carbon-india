"""Apply a data-backed GEDI->field-calibrated AGB bias correction (review §23) to O2 biomass stock and
O5 biomass-at-risk, and report corrected (PRIMARY) alongside raw-GEDI (FLOOR). SOC unchanged; the
SOC-dominated total carbon-at-risk stays the robust headline.

Correction factor f_site = field/GEDI ratio = 1 / median(GEDI/Simard) at footprints (Simard/CMS, ORNL 1665).
CAUTION at thin-n: per-site factor only where n>=100 (sundarbans, coringa); else use the POOLED-ROBUST
factor (median GEDI/Simard pooled over the n>=100 sites). Bootstrap 90% CI on each ratio -> band on corrected.
Framing: "corrected" = GEDI scaled to the field-calibrated (Simard/Banerjee) LEVEL, not ground truth
(Simard is yr2000 + has SRTM/allometry error; scalar is first-order, GEDI saturation may make true bias
AGB-dependent). Writes outputs/sdm/agb_corrected.json.
  python scripts/agb_correct.py
"""
from __future__ import annotations
import json, glob, warnings, argparse, sys
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, rasterio, yaml
from rasterio.warp import reproject, Resampling

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove import params as PM                                              # noqa: E402
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
CF = 0.47
NROBUST = 100


def _coords(df):
    import json as J
    lon, lat = [], []
    for g in df[".geo"]:
        c = J.loads(g)["coordinates"]; lon.append(c[0]); lat.append(c[1])
    return np.array(lon), np.array(lat)


def _ratios(site):
    """per-footprint GEDI/Simard ratio array."""
    gf = ROOT / f"data/raw/gedi_{site}.csv"; sf = ROOT / f"data/raw/simard_agb_{site}.tif"
    if not (gf.exists() and sf.exists()):
        return None
    df = pd.read_csv(gf); df = df[np.isfinite(df["agbd"]) & (df["agbd"] > 0)]
    lon, lat = _coords(df)
    with rasterio.open(sf) as d:
        sim = np.array([v[0] for v in d.sample(zip(lon, lat))], float)
    g = df["agbd"].to_numpy(float)
    m = np.isfinite(sim) & (sim > 0)
    return g[m] / sim[m]


def _boot_med(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(x, len(x), replace=True)) for _ in range(n)]
    return float(np.median(x)), float(np.percentile(meds, 5)), float(np.percentile(meds, 95))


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
    fs = sorted(glob.glob(str(ROOT / patt))); return fs[-1] if fs else None


def main():
    rs = yaml.safe_load(open(ROOT / "code/config/sites.yaml"))["sites"]
    # 1) ratios + factors
    rat = {s: _ratios(s) for s in SITES}; rat = {s: r for s, r in rat.items() if r is not None and len(r)}
    robust = [s for s in rat if len(rat[s]) >= NROBUST]
    pooled = np.concatenate([rat[s] for s in robust]) if robust else np.concatenate(list(rat.values()))
    pmed, plo, phi = _boot_med(pooled)
    pooled_factor = (1 / pmed, 1 / phi, 1 / plo)  # factor = 1/ratio (note CI inverts)
    fac = {}
    for s in rat:
        if len(rat[s]) >= NROBUST:
            med, lo, hi = _boot_med(rat[s]); fac[s] = (1 / med, 1 / hi, 1 / lo, "per-site", len(rat[s]))
        else:
            fac[s] = (*pooled_factor, "pooled-robust", len(rat[s]))
    print(f"pooled-robust factor (n>={NROBUST} sites {robust}) = {pooled_factor[0]:.2f} "
          f"[{pooled_factor[1]:.2f}-{pooled_factor[2]:.2f}]")
    for s in SITES:
        if s in fac:
            f = fac[s]; print(f"  {s:13s}: factor x{f[0]:.2f} [{f[1]:.2f}-{f[2]:.2f}] ({f[3]}, n={f[4]})")

    # 2) O2 biomass STOCK per site (sum over mangrove) raw + corrected
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--bounds", default="outputs/sdm/o4o5_bounds.json",
                     help="carbon-at-risk bounds to scale (default: the legacy single-basin bounds)")
    _ap.add_argument("--out", default="outputs/sdm/agb_corrected.json")
    _ap.add_argument("--carbon-tag", default="",
                     help="'' -> carbon_total_<site>_*.tif / agb_<site>_*.tif (published); 'v3' -> *_v3_<site>_*.tif")
    _ap.add_argument("--factors-json", default=None,
                     help="use these factors ({'factors': {site: {x, lo, hi, mode, n}}}, e.g. agb_factors_v3.json, "
                          "re-based on the corrected map) instead of the GEDI/Simard factors computed above")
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
    factors_source = "computed here: 1/median(GEDI/Simard) at footprints"
    if _a.factors_json:
        ext = json.loads((ROOT / _a.factors_json).read_text())["factors"]
        miss = [s for s in SITES if s not in ext]
        if miss:
            raise SystemExit(f"{_a.factors_json}: no factor for {miss}")
        fac = {s: (float(ext[s]["x"]), float(ext[s]["lo"]), float(ext[s]["hi"]), ext[s]["mode"], int(ext[s]["n"]))
               for s in SITES}
        factors_source = str(_a.factors_json)
        print(f"FACTORS from {factors_source}: " + ", ".join(f"{s} x{fac[s][0]:.3f}" for s in SITES))
    elif _ctag:
        raise SystemExit("--carbon-tag given without --factors-json: the GEDI/Simard factor assumes the published "
                         "map's level and must not be applied to a corrected map (P39 B3)")
    bounds = json.loads((ROOT / _a.bounds).read_text())
    out = {"factors": {s: {"x": round(fac[s][0], 3), "lo": round(fac[s][1], 3), "hi": round(fac[s][2], 3),
                           "mode": fac[s][3], "n": fac[s][4]} for s in fac},
           "factors_source": factors_source,
           "framing": "corrected = GEDI scaled to field-calibrated (Simard/CMS, Banerjee) LEVEL; first-order "
                      "multiplicative scalar; Simard yr2000 has its own error; SOC unchanged.", "sites": {}}
    if P:
        out["params"] = {"path": _a.params, "version": P.version, "carbon_fraction": cfv,
                         "pixel_area": P.pixel_area, "agb_tag": _atag}
    for s in SITES:
        ef = _latest(f"outputs/extent/extent_{s}_2025.tif") or _latest(f"outputs/extent/extent_{s}_*.tif")
        af = _latest(f"outputs/carbon/agb_{_atg}{s}_*.tif"); cfp = _latest(f"outputs/carbon/carbon_total_{_ctag}{s}_*.tif")
        if not (ef and af and cfp and s in fac):
            continue
        with rasterio.open(ef) as e:
            ext = e.read(1); prof = e.profile
        Rs = P.rho(s) if P else float(rs[s]["root_to_shoot"]); f, flo, fhi = fac[s][0], fac[s][1], fac[s][2]
        agb = _reproj(af, prof); ctot = _reproj(cfp, prof)
        bioC = cfv * (1 + Rs) * agb; soc = np.clip(ctot - bioC, 0, None)
        px_ha = P.px_ha(prof) if P else (abs(prof["transform"].a) * 111320) * (abs(prof["transform"].e) * 111320) / 1e4
        m = (ext == 1) & np.isfinite(bioC)
        bio_raw = float(np.nansum(bioC[m]) * px_ha / 1e6); soc_stock = float(np.nansum(soc[m]) * px_ha / 1e6)
        soc_filled = None                             # F-087: soil on filled pixels (v4 fill sites)
        if P and P.soc_gap_fill != "none":
            soc_filled = 0.0
            if P.fills(s):
                gapf = ROOT / f"outputs/carbon/soc_filled_{_ctag}{s}_2025.tif"
                if not gapf.exists():
                    raise SystemExit(f"{s}: {gapf} not found (the params fill this site)")
                soc_filled = float(np.nansum(soc[m & (_reproj(gapf, prof) > 0.5)]) * px_ha / 1e6)
        sc = {"biomass_stock_MtC": {"raw_floor": round(bio_raw, 3), "corrected": round(bio_raw * f, 3),
                                    "corr_lo": round(bio_raw * flo, 3), "corr_hi": round(bio_raw * fhi, 3)},
              "soc_stock_MtC": round(soc_stock, 3),
              "total_stock_MtC": {"raw": round(bio_raw + soc_stock, 3), "corrected": round(bio_raw * f + soc_stock, 3)},
              "at_risk": {}}
        for ssp, sd in bounds["sites"].get(s, {}).get("scenarios", {}).items():
            braw = sd["noaccr"]["biomass_at_risk_MtC"]; so = sd["noaccr"]["soc_at_risk_MtC"]
            sc["at_risk"][ssp] = {"biomass_raw_floor": round(braw, 4), "biomass_corrected": round(braw * f, 4),
                                  "biomass_corr_lo": round(braw * flo, 4), "biomass_corr_hi": round(braw * fhi, 4),
                                  "soc_at_risk": round(so, 4),
                                  "total_corrected": round(braw * f + so, 4), "total_raw": round(braw + so, 4)}
            if "soc_sd_MtC" in sd["noaccr"]:          # v4: soil SD from the Maxwell 95 % interval layers
                sc["at_risk"][ssp]["soc_sd_at_risk"] = sd["noaccr"]["soc_sd_MtC"]
            if "soc_filled_MtC" in sd["noaccr"]:      # v4: soil on filled pixels (lower bound = total - this)
                sc["at_risk"][ssp]["soc_filled_at_risk"] = sd["noaccr"]["soc_filled_MtC"]
        if soc_filled is not None:
            sc["soc_filled_stock_MtC"] = round(soc_filled, 3)
        out["sites"][s] = sc
        print(f"  {s:13s}: biomass stock {bio_raw:.2f}->{bio_raw*f:.2f} MtC | SOC {soc_stock:.1f} | "
              f"total {bio_raw+soc_stock:.1f}->{bio_raw*f+soc_stock:.1f}")

    # 3) national
    def natsum(key, sub):
        return round(sum(out["sites"][s][key][sub] for s in out["sites"] if key in out["sites"][s]), 2)
    nat = {"biomass_stock_raw": round(sum(out["sites"][s]["biomass_stock_MtC"]["raw_floor"] for s in out["sites"]), 2),
           "biomass_stock_corrected": round(sum(out["sites"][s]["biomass_stock_MtC"]["corrected"] for s in out["sites"]), 2),
           "soc_stock": round(sum(out["sites"][s]["soc_stock_MtC"] for s in out["sites"]), 2)}
    nat["total_stock_raw"] = round(nat["biomass_stock_raw"] + nat["soc_stock"], 2)
    nat["total_stock_corrected"] = round(nat["biomass_stock_corrected"] + nat["soc_stock"], 2)
    risk = {}
    for ssp in ["ssp245_2050", "ssp585_2100"]:
        braw = sum(out["sites"][s]["at_risk"][ssp]["biomass_raw_floor"] for s in out["sites"] if ssp in out["sites"][s]["at_risk"])
        bcor = sum(out["sites"][s]["at_risk"][ssp]["biomass_corrected"] for s in out["sites"] if ssp in out["sites"][s]["at_risk"])
        so = sum(out["sites"][s]["at_risk"][ssp]["soc_at_risk"] for s in out["sites"] if ssp in out["sites"][s]["at_risk"])
        risk[ssp] = {"biomass_raw": round(braw, 3), "biomass_corrected": round(bcor, 3), "soc": round(so, 3),
                     "total_raw": round(braw + so, 3), "total_corrected": round(bcor + so, 3)}
    out["national"] = {"stock": nat, "carbon_at_risk_noaccr": risk}
    (ROOT / _a.out).write_text(json.dumps(out, indent=2))
    print("\nNATIONAL STOCK: biomass raw %.1f -> corrected %.1f | SOC %.1f | total %.1f -> %.1f MtC"
          % (nat["biomass_stock_raw"], nat["biomass_stock_corrected"], nat["soc_stock"],
             nat["total_stock_raw"], nat["total_stock_corrected"]))
    for ssp, d in risk.items():
        print(f"  carbon-at-risk {ssp}: biomass {d['biomass_raw']:.2f}->{d['biomass_corrected']:.2f} | "
              f"SOC {d['soc']:.2f} | TOTAL {d['total_raw']:.2f}->{d['total_corrected']:.2f} MtC")
    print("saved -> outputs/sdm/agb_corrected.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

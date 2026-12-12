#!/usr/bin/env python
"""Re-base the GEDI->field AGB bias factor onto the corrected (v3) biomass map (P39 step B3, F-064).

The published factor is f_site = 1 / median(GEDI_agbd / Simard) at footprints (agb_correct.py). It assumes the
map reproduces the GEDI label level it was trained on; the corrected map breaks that assumption unevenly
(Bhitarkanika reads 1.37x Simard before any correction, so x2.53 would contradict the factor's own logic).
The factor is therefore re-estimated on the SAME pixels against the SAME reference, with the corrected map
value in place of the GEDI label:

    f_site = 1 / median(map_v3 / Simard)   at footprint pixels; per-site only where n >= NROBUST (100),
                                           else the pooled-robust factor over the n >= 100 sites.

  1 PARITY: with the GEDI label as numerator and the published footprint mask, this harness must reproduce the
    factors in outputs/sdm/agb_corrected.json exactly, before the map is substituted for anything.
  2 COMPARABLE: both numerators are then re-estimated on one common mask (GEDI, Simard and map all valid) so
    published-basis and re-based factors differ only by the numerator.
  3 Re-based factors are reported unclamped AND clamped as f = max(1, f).

Simard/CMS (ORNL 1665) is a YEAR-2000 reference and the maps are 2025, so the reference is a floor and not a
target: the CLAMPED factor is the primary rule. It is one-sided by construction, which biases corrected stocks
upward; that is disclosed, the binding sites are named, and the unclamped value is carried as a sensitivity.
No site is scaled down. Writes outputs/sdm/agb_factor_rebase.json only.

  python code/scripts/agb_factor_rebase.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.warp import transform as warp_transform

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import agb_correct as AC                      # safe: has a __main__ guard

SITES = AC.SITES


def _footprints(site):
    """GEDI label, Simard value and corrected-map value at every footprint, with the published mask."""
    gf = ROOT / f"data/raw/gedi_{site}.csv"; sf = ROOT / f"data/raw/simard_agb_{site}.tif"
    mf = ROOT / f"outputs/carbon/agb_v3_{site}_2025.tif"
    if not (gf.exists() and sf.exists()):
        return None
    df = pd.read_csv(gf); df = df[np.isfinite(df["agbd"]) & (df["agbd"] > 0)]
    lon, lat = AC._coords(df)
    g = df["agbd"].to_numpy(float)
    with rasterio.open(sf) as d:
        sim = np.array([v[0] for v in d.sample(zip(lon, lat))], float)
    pub_mask = np.isfinite(sim) & (sim > 0)                      # exactly agb_correct._ratios
    mp = np.full(len(g), np.nan)
    if mf.exists():
        with rasterio.open(mf) as d:
            xs, ys = (warp_transform("EPSG:4326", d.crs, list(lon), list(lat))
                      if d.crs and d.crs.to_string() != "EPSG:4326" else (list(lon), list(lat)))
            mp = np.array([v[0] for v in d.sample(zip(xs, ys))], float)
            nod = d.nodata
        if nod is not None:
            mp = np.where(mp == nod, np.nan, mp)
    return {"gedi": g, "simard": sim, "map": mp, "pub_mask": pub_mask, "map_present": mf.exists()}


def _factor(ratios):
    med, lo, hi = AC._boot_med(ratios)
    return {"x": round(1 / med, 3), "lo": round(1 / hi, 3), "hi": round(1 / lo, 3), "n": int(len(ratios))}


def _assign(rat, label):
    """agb_correct's own rule: per-site above NROBUST, else pooled-robust over the n>=NROBUST sites."""
    robust = [s for s in rat if len(rat[s]) >= AC.NROBUST]
    if not robust:
        raise SystemExit(f"{label}: no site reaches n>={AC.NROBUST}")
    pooled = _factor(np.concatenate([rat[s] for s in robust]))
    out = {}
    for s in rat:
        if len(rat[s]) >= AC.NROBUST:
            out[s] = {**_factor(rat[s]), "mode": "per-site"}
        else:
            out[s] = {**pooled, "mode": "pooled-robust", "n": int(len(rat[s]))}
    return out, pooled, robust


def main():
    fp = {s: _footprints(s) for s in SITES}
    fp = {s: v for s, v in fp.items() if v is not None}
    missing_map = [s for s, v in fp.items() if not v["map_present"]]

    # ---- 1) PARITY on the published basis and mask
    pub_rat = {s: v["gedi"][v["pub_mask"]] / v["simard"][v["pub_mask"]] for s, v in fp.items()}
    pub_fac, _, pub_robust = _assign(pub_rat, "parity")
    ref = json.loads((ROOT / "outputs/sdm/agb_corrected.json").read_text())["factors"]
    bad = []
    for s, f in pub_fac.items():
        r = ref.get(s)
        if r is None:
            continue
        for k in ("x", "lo", "hi", "n"):
            if abs(f[k] - r[k]) > (0 if k == "n" else 1e-3):
                bad.append((s, k, f[k], r[k]))
        if f["mode"] != r["mode"]:
            bad.append((s, "mode", f["mode"], r["mode"]))
    if bad:
        raise SystemExit(f"PARITY FAIL -- published factors not reproduced: {bad}")
    print(f"PARITY OK: agb_corrected.json factors reproduced (per-site sites {pub_robust})", flush=True)

    # ---- 2) one common mask so the two numerators are directly comparable
    com = {s: v["pub_mask"] & np.isfinite(v["map"]) & (v["map"] > 0) for s, v in fp.items() if v["map_present"]}
    if not com:
        raise SystemExit("no corrected map available yet")
    old_rat = {s: fp[s]["gedi"][m] / fp[s]["simard"][m] for s, m in com.items()}
    new_rat = {s: fp[s]["map"][m] / fp[s]["simard"][m] for s, m in com.items()}
    old_fac, _, _ = _assign(old_rat, "common/gedi")
    new_fac, new_pooled, new_robust = _assign(new_rat, "common/map")

    rep = {"doc": __doc__.split("\n\n")[0],
           "status": "PRELIMINARY -- corrected map missing for " + ", ".join(missing_map) if missing_map else "FINAL",
           "nrobust": AC.NROBUST, "parity": "agb_corrected.json factors reproduced exactly",
           "pooled_robust_sites_rebased": new_robust, "pooled_robust_factor_rebased": new_pooled,
           "published_factors": {s: ref[s] for s in ref}, "sites": {}}
    for s in com:
        kept = int(com[s].sum()); pubn = int(fp[s]["pub_mask"].sum())
        unc = new_fac[s]; clamped = max(1.0, unc["x"])
        rep["sites"][s] = {
            "n_footprints_published_mask": pubn, "n_footprints_common_mask": kept,
            "median_gedi_over_simard": round(float(np.median(old_rat[s])), 4),
            "median_map_over_simard": round(float(np.median(new_rat[s])), 4),
            "factor_published_basis": old_fac[s], "factor_rebased_unclamped": unc,
            "factor_rebased_clamped": round(clamped, 3), "clamp_binds": clamped > unc["x"],
            "ratio_to_published": round(unc["x"] / ref[s]["x"], 3) if s in ref else None}
    binding = [s for s, r in rep["sites"].items() if r["clamp_binds"]]
    rep["clamp_binds_at"] = binding
    rep["clamp_note"] = ("f = max(1, level-match) is applied uniformly to all sites; it is one-sided by "
                         "construction and so biases corrected stocks upward. Binding sites: "
                         f"{binding or 'none'}. Unclamped values are the sensitivity.")
    (ROOT / "outputs/sdm/agb_factor_rebase.json").write_text(json.dumps(rep, indent=2))

    print(f"\n{'site':13s} {'n(pub/com)':>12s} {'med G/S':>8s} {'med M/S':>8s} {'f pub':>7s} {'f new':>7s} {'clamped':>8s} {'mode':>14s}")
    for s, r in rep["sites"].items():
        print(f"{s:13s} {str(r['n_footprints_published_mask'])+'/'+str(r['n_footprints_common_mask']):>12s} "
              f"{r['median_gedi_over_simard']:8.3f} {r['median_map_over_simard']:8.3f} "
              f"{ref[s]['x']:7.3f} {r['factor_rebased_unclamped']['x']:7.3f} {r['factor_rebased_clamped']:8.3f} "
              f"{r['factor_rebased_unclamped']['mode']:>14s}")
    print("\nstatus:", rep["status"]); print("clamp binds at:", binding or "none")
    print("saved -> outputs/sdm/agb_factor_rebase.json")


if __name__ == "__main__":
    main()

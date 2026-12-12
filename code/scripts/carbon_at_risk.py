#!/usr/bin/env python
"""O5 — carbon-at-risk synthesis (InVEST-style), from the new O4.

Replaces the old "current carbon x MVI x AGB-projected-delta" synthesis (which depended on the failed
ConvLSTM). New, validatable formulation (review §13.5): combine present-day carbon STOCK with the SDM's
projected OCCURRENCE/area loss under each SSP:

  carbon_at_risk(site, ssp) = present_carbon_stock(site) x area_loss_fraction(site, ssp)

where present_carbon_stock = sum(carbon_total_density [MgC/ha] x pixel_area [ha]) over mangrove, and
area_loss_fraction = the relative-niche SLR-squeeze 'drowned' fraction from outputs/sdm/sdm_pivot_<site>.json.
This is the InVEST Coastal Blue Carbon logic (area change x carbon density; InVEST has a published Krishna
Delta application). Integrates structure via the real carbon density (not area only — MCPI lesson,
s41467-024-54349-0). Priority rank = carbon-at-risk. pichavaram excluded (no carbon, data-limited).

  python scripts/carbon_at_risk.py
"""
from __future__ import annotations
import sys, json, glob
from pathlib import Path
import numpy as np, rasterio
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SSPS = ["ssp126_2050", "ssp245_2050", "ssp585_2050", "ssp585_2100"]


def present_stock_MgC(site):
    """Sum carbon density (MgC/ha) x pixel-area (ha) over mangrove pixels, latest year."""
    fs = sorted(glob.glob(str(ROOT / f"outputs/carbon/carbon_total_{site}_*.tif")))
    if not fs:
        return None, None
    with rasterio.open(fs[-1]) as d:
        a = d.read(1); t = d.transform
    px_ha = (abs(t.a) * 111320) * (abs(t.e) * 111320) / 1e4
    v = a[np.isfinite(a) & (a > 0)]
    return float(v.sum() * px_ha), fs[-1].split("_")[-1].replace(".tif", "")


def main():
    sites = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
    rows = []
    for s in sites:
        stock, yr = present_stock_MgC(s)
        jf = ROOT / f"outputs/sdm/sdm_pivot_{s}.json"
        if stock is None or not jf.exists():
            print(f"  {s}: skip (stock={stock is not None}, sdm={jf.exists()})"); continue
        proj = json.loads(jf.read_text())["projection"]
        row = {"site": s, "carbon_stock_MtC": stock / 1e6, "year": yr}
        for ssp in SSPS:
            frac = proj.get(ssp, {}).get("drowned_pct", float("nan")) / 100.0
            row[ssp] = stock * frac / 1e6        # carbon at risk in MtC
        rows.append(row)

    print(f"{'site':13s}{'stock_MtC':>10s}" + "".join(f"{s.replace('_',chr(10))[:10]:>11s}" for s in SSPS))
    print("  (carbon-at-risk in MtC = MtC of present carbon in mangrove projected to be lost/drowned per SSP)")
    for r in sorted(rows, key=lambda x: -x.get("ssp245_2050", 0)):
        print(f"{r['site']:13s}{r['carbon_stock_MtC']:10.2f}" +
              "".join(f"{r[s]:11.3f}" for s in SSPS))

    print(f"\nPRIORITY RANK (by carbon-at-risk under ssp245_2050):")
    for i, r in enumerate(sorted(rows, key=lambda x: -x.get("ssp245_2050", 0)), 1):
        print(f"  {i}. {r['site']:13s} {r['ssp245_2050']:.3f} MtC at risk "
              f"({100*r['ssp245_2050']/r['carbon_stock_MtC']:.1f}% of its {r['carbon_stock_MtC']:.2f} MtC stock)")

    out = ROOT / "outputs" / "sdm" / "carbon_at_risk.json"
    out.write_text(json.dumps(rows, indent=2))
    tot = sum(r["carbon_stock_MtC"] for r in rows)
    risk245 = sum(r["ssp245_2050"] for r in rows); risk585 = sum(r["ssp585_2100"] for r in rows)
    print(f"\nTOTAL across 6 sites: stock={tot:.1f} MtC; at-risk ssp245_2050={risk245:.2f} MtC "
          f"({100*risk245/tot:.1f}%); ssp585_2100={risk585:.2f} MtC ({100*risk585/tot:.1f}%)")
    print(f"saved -> outputs/sdm/carbon_at_risk.json")
    print("\nCAVEATS: area-loss from relative-niche SLR-squeeze (no accretion/migration-gain credit -> "
          "conservative/upper bound); carbon stock SOC-dominated, biomass GEDI-low-biased (review §12.2); "
          "pichavaram excluded (data-limited).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

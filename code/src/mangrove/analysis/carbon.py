"""Total ecosystem carbon (PLAN.md §4.2):  C = 0.47*AGB + 0.47*Rs*AGB + SOC.
Pure numpy — testable."""
from __future__ import annotations

import numpy as np


def carbon_components(agb: np.ndarray, soc: np.ndarray, root_to_shoot: float,
                      carbon_fraction: float = 0.47, pools: list[str] | None = None):
    """Total ecosystem carbon = sum of the configured carbon pools (registry). Default pools
    {agb, bgb, soc} reproduce the original c_agb/c_bgb/soc/c_total result exactly; adding a pool
    (deadwood, litter, …) = register it in plugins/carbon_pools.py + list it in `carbon_pools:`."""
    from ..registry import CARBON_POOLS, load_plugins
    load_plugins()
    agb = np.asarray(agb, float)
    soc = np.asarray(soc, float)
    pools = pools or ["agb", "bgb", "soc"]
    ctx = {"carbon_fraction": carbon_fraction, "root_to_shoot": root_to_shoot}
    contrib = {n: np.asarray(CARBON_POOLS[n](agb, soc, ctx), float) for n in pools}
    out = {"c_total": sum(contrib.values())}
    # back-compat aliases for the default pools
    for k, n in (("c_agb", "agb"), ("c_bgb", "bgb"), ("soc", "soc")):
        if n in contrib:
            out[k] = contrib[n]
    return out


def total_carbon(agb, soc, root_to_shoot, carbon_fraction=0.47):
    return carbon_components(agb, soc, root_to_shoot, carbon_fraction)["c_total"]


def carbon_fraction_sensitivity(comp: dict, cf_primary: float, cf_values) -> dict:
    """Mean total-carbon DENSITY (Mg C/ha) under alternative carbon fractions, WITHOUT changing the
    primary product. Biomass pools (AGB+BGB) scale linearly with CF; SOC is CF-independent, so this is
    derived analytically from the primary components dict. Returns {cf: mean_total_density}. Used to
    report the species/literature CF sensitivity band (~0.458-0.498) alongside the validated 0.47."""
    c_bio = np.asarray(comp.get("c_agb", 0.0), float) + np.asarray(comp.get("c_bgb", 0.0), float)
    soc = np.asarray(comp.get("soc", 0.0), float)
    out = {}
    for cf in cf_values:
        out[round(float(cf), 4)] = float(np.nanmean((cf / cf_primary) * c_bio + soc))
    return out


def soc_sensitivity(agb, soc, root_to_shoot, frac=0.10, carbon_fraction=0.47):
    """Return (low, mid, high) total carbon for SOC +/- frac."""
    soc = np.asarray(soc, float)
    base = total_carbon(agb, soc, root_to_shoot, carbon_fraction)
    lo = total_carbon(agb, soc * (1 - frac), root_to_shoot, carbon_fraction)
    hi = total_carbon(agb, soc * (1 + frac), root_to_shoot, carbon_fraction)
    return lo, base, hi


def stock_megagrams(carbon_density_mg_ha: np.ndarray, pixel_area_m2: float) -> float:
    """Sum a per-pixel carbon-density (Mg C/ha) map to a total stock (Mg C)."""
    d = np.asarray(carbon_density_mg_ha, float)
    ha_per_pixel = pixel_area_m2 / 10000.0
    return float(np.nansum(d) * ha_per_pixel)

"""GCM-ensemble provenance: where our 5-GCM NEX-GDDP-CMIP6 subset sits in the full CMIP6
equilibrium-climate-sensitivity (ECS) / transient-climate-response (TCR) distribution.

This is a PURELY ADDITIVE reporting artifact. It does NOT weight, reweight, screen, or otherwise
alter any projection — the ConvLSTM still ingests the unweighted 5-GCM ensemble exactly as before.
Its sole purpose is to answer the top reviewer concern flagged in SCIENCE_VALIDATION.md (the 5-GCM
selection): CMIP6 ECS spans ~1.8-5.6 K with a documented "hot-model" skew and model genealogy, so a
small subset "can land anywhere". The standard, expected response is to SHOW the chosen models'
sensitivities against the published distribution. Ours bracket it (cold INM-CM5-0 -> hot ACCESS-CM2)
with a subset-mean ECS near the IPCC AR6 best estimate, rather than clustering hot.

Sources (publication-grade):
  ECS (K): Zelinka et al. 2020, GRL 47:e2019GL085782 (mzelinka/cmip56_forcing_feedback_ecs) — verified.
  TCR (K): Meehl et al. 2020, Sci. Adv. 6:eaba1981 (CMIP6 TCR range 1.3-3.0 K).
  CMIP6 ECS extremes 1.83 (INM-CM4-8) .. 5.64 (CanESM5, CNRM-ESM2-1): Zelinka et al. 2020.
  AR6 ECS best estimate 3.0 K (very likely 2.0-5.0 K): IPCC AR6 WG1 Ch.7.
"""
from __future__ import annotations

import pandas as pd

# Per-GCM ECS (Zelinka 2020, verified) and TCR (Meehl 2020), in K.
GCM_SENSITIVITY = {
    "ACCESS-CM2":    {"ecs": 4.66, "tcr": 2.10},
    "EC-Earth3":     {"ecs": 4.26, "tcr": 2.30},
    "GFDL-ESM4":     {"ecs": 2.65, "tcr": 1.63},
    "INM-CM5-0":     {"ecs": 1.92, "tcr": 1.33},
    "MPI-ESM1-2-HR": {"ecs": 2.98, "tcr": 1.66},
}

CMIP6_ECS_MIN, CMIP6_ECS_MAX = 1.83, 5.64    # Zelinka et al. 2020 (full CMIP6 archive)
CMIP6_TCR_MIN, CMIP6_TCR_MAX = 1.30, 3.00    # Meehl et al. 2020
AR6_ECS_BEST = 3.0                            # IPCC AR6 WG1 best estimate

SOURCES = {
    "ecs": "Zelinka et al. 2020, GRL 47:e2019GL085782",
    "tcr": "Meehl et al. 2020, Sci. Adv. 6:eaba1981",
    "ar6": "IPCC AR6 WG1 Ch.7 (ECS best estimate 3.0 K; very likely 2.0-5.0 K)",
}


def _ecs_class(ecs: float) -> str:
    if ecs < 2.5:
        return "cold (low-sensitivity)"
    if ecs > 4.0:
        return "hot (high-sensitivity)"
    return "central"


def positioning_table(gcms=None) -> pd.DataFrame:
    """Per-GCM ECS/TCR and fractional position within the CMIP6 ECS span [1.83, 5.64] K
    (0 = coldest CMIP6 model, 1 = hottest). Unknown GCMs are skipped (with no row)."""
    gcms = list(gcms) if gcms else list(GCM_SENSITIVITY)
    span = CMIP6_ECS_MAX - CMIP6_ECS_MIN
    rows = []
    for g in gcms:
        s = GCM_SENSITIVITY.get(g)
        if not s:
            continue
        rows.append({"gcm": g, "ecs_K": s["ecs"], "tcr_K": s["tcr"],
                     "ecs_range_position": round((s["ecs"] - CMIP6_ECS_MIN) / span, 3),
                     "class": _ecs_class(s["ecs"])})
    return pd.DataFrame(rows, columns=["gcm", "ecs_K", "tcr_K", "ecs_range_position", "class"])


def positioning_summary(gcms=None) -> dict:
    """Subset-vs-CMIP6 summary: subset mean ECS vs AR6 best estimate, the subset's ECS bracket,
    the fraction of the CMIP6 ECS span it covers, and whether it brackets the best estimate."""
    df = positioning_table(gcms)
    ecs = df["ecs_K"]
    cmip6_span = CMIP6_ECS_MAX - CMIP6_ECS_MIN
    return {
        "n_gcms": int(len(df)),
        "subset_ecs_mean": round(float(ecs.mean()), 3) if len(df) else None,
        "ar6_ecs_best": AR6_ECS_BEST,
        "subset_ecs_min": float(ecs.min()) if len(df) else None,
        "subset_ecs_max": float(ecs.max()) if len(df) else None,
        "cmip6_ecs_min": CMIP6_ECS_MIN,
        "cmip6_ecs_max": CMIP6_ECS_MAX,
        "ecs_span_covered_frac": round(float((ecs.max() - ecs.min()) / cmip6_span), 3) if len(df) else None,
        "brackets_ar6_best": bool(ecs.min() <= AR6_ECS_BEST <= ecs.max()) if len(df) else False,
        "sources": SOURCES,
    }

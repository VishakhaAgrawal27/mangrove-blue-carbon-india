"""Carbon-at-risk synthesis (PLAN.md §4.5).

ΔC(site, year, scenario) = C_current - C_projected ; Priority ~ rank(ΔC * MVI).
Operates on per-site scalar/array summaries; emits a tidy DataFrame for tables/figures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def delta_carbon(c_current: float, c_projected: float) -> float:
    return float(c_current) - float(c_projected)


def build_risk_table(records: list[dict]) -> pd.DataFrame:
    """records: dicts with site, scenario, year, c_current, c_projected, mvi (mean).
    Returns DataFrame with delta_c and a within-(scenario,year) priority rank."""
    df = pd.DataFrame(records)
    req = {"site", "scenario", "year", "c_current", "c_projected", "mvi"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"risk table missing columns: {missing}")
    df["delta_c"] = df["c_current"] - df["c_projected"]
    df["risk_score"] = df["delta_c"].clip(lower=0) * df["mvi"]   # NaN if MVI missing for the site
    # A site with no MVI map stays HONESTLY unranked (<NA>) — never coerced to a fabricated position.
    # Int64 (nullable) avoids the astype(int)-on-NaN crash while keeping integer ranks for valid sites.
    df["priority_rank"] = (df.groupby(["scenario", "year"])["risk_score"]
                           .rank(ascending=False, method="min").astype("Int64"))
    return df.sort_values(["scenario", "year", "priority_rank"]).reset_index(drop=True)


def scenario_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total carbon-at-risk per (scenario, year) across sites."""
    return (df.groupby(["scenario", "year"])
            .agg(total_delta_c=("delta_c", "sum"),
                 mean_mvi=("mvi", "mean"),
                 n_sites=("site", "nunique"))
            .reset_index())

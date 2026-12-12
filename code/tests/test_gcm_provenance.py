"""Tests for the additive GCM ECS/TCR positioning report (reviewer-win, alters no projection)."""
import math

from mangrove.analysis.gcm_provenance import (
    positioning_table, positioning_summary, GCM_SENSITIVITY,
    CMIP6_ECS_MIN, CMIP6_ECS_MAX, AR6_ECS_BEST,
)

FIVE = ["ACCESS-CM2", "EC-Earth3", "GFDL-ESM4", "INM-CM5-0", "MPI-ESM1-2-HR"]


def test_table_has_all_five_models_in_cmip6_range():
    df = positioning_table(FIVE)
    assert list(df["gcm"]) == FIVE
    # every ECS/TCR within the full CMIP6 ECS bounds and physically sane
    for _, r in df.iterrows():
        assert CMIP6_ECS_MIN <= r["ecs_K"] <= CMIP6_ECS_MAX
        assert 0.0 <= r["ecs_range_position"] <= 1.0
        assert 1.0 <= r["tcr_K"] <= 3.0


def test_subset_brackets_distribution_and_best_estimate():
    """The defensible story: the 5 GCMs bracket the range (cold INM -> hot ACCESS) and span the
    AR6 best estimate, rather than clustering hot."""
    s = positioning_summary(FIVE)
    assert s["n_gcms"] == 5
    assert s["subset_ecs_min"] == GCM_SENSITIVITY["INM-CM5-0"]["ecs"]   # coldest
    assert s["subset_ecs_max"] == GCM_SENSITIVITY["ACCESS-CM2"]["ecs"]  # hottest
    assert s["brackets_ar6_best"] is True                              # min <= 3.0 <= max
    assert s["subset_ecs_min"] <= AR6_ECS_BEST <= s["subset_ecs_max"]
    # subset mean is near (within 0.5 K of) the AR6 best estimate, not hot-skewed away from it
    assert abs(s["subset_ecs_mean"] - AR6_ECS_BEST) < 0.5
    assert 0.0 < s["ecs_span_covered_frac"] <= 1.0


def test_unknown_gcm_skipped_not_fabricated():
    df = positioning_table(["ACCESS-CM2", "NOT-A-REAL-MODEL"])
    assert list(df["gcm"]) == ["ACCESS-CM2"]


def test_ecs_position_monotonic_with_ecs():
    df = positioning_table(FIVE).sort_values("ecs_K").reset_index(drop=True)
    pos = list(df["ecs_range_position"])
    assert pos == sorted(pos)  # position increases with ECS

"""NEX-GDDP catalog filename resolution (handles grid label + dataset-version suffix)."""
from mangrove.download.manual.nexgddp_nccs import _pick_for_year


def test_pick_handles_version_suffix_and_var():
    names = ["tas_day_ACCESS-CM2_ssp126_r1i1p1f1_gn_2030_v2.0.nc",
             "tas_day_ACCESS-CM2_ssp126_r1i1p1f1_gn_2031_v2.0.nc",
             "pr_day_ACCESS-CM2_ssp126_r1i1p1f1_gn_2030_v2.0.nc"]
    assert _pick_for_year(names, "tas", "ACCESS-CM2", 2030) == names[0]
    assert _pick_for_year(names, "pr", "ACCESS-CM2", 2030) == names[2]
    assert _pick_for_year(names, "tas", "ACCESS-CM2", 2099) is None


def test_pick_handles_grid_variants_and_no_version():
    names = ["tas_day_INM-CM5-0_ssp126_r1i1p1f1_gr1_2040.nc"]
    assert _pick_for_year(names, "tas", "INM-CM5-0", 2040) == names[0]


def test_pick_takes_latest_version_when_multiple():
    names = ["tas_day_X_ssp126_r1i1p1f1_gn_2030_v1.1.nc",
             "tas_day_X_ssp126_r1i1p1f1_gn_2030_v2.0.nc"]
    assert _pick_for_year(names, "tas", "X", 2030).endswith("v2.0.nc")

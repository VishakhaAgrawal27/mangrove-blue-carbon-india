"""params_v3.yaml must equal the v3 values the scripts used; pixel areas must follow their stated rule."""
import json
from pathlib import Path

import pytest
import yaml
from affine import Affine

from mangrove import params as PM

CFG = Path(__file__).resolve().parents[1] / "config"
DATA = Path(__file__).resolve().parents[2] / "data"
SIX = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def test_params_v3_equals_the_v3_sources():
    p = PM.Params(CFG / "params_v3.yaml")
    sites = yaml.safe_load((CFG / "sites.yaml").read_text())["sites"]
    tidal = json.loads((DATA / "tidal_datum.json").read_text())["sites"]
    assert p.cf == 0.47 and p.bio_rel == 0.39 and p.soc_rel == 0.10 and p.pixel_area == "legacy"
    assert p.same_grid_read == "bilinear"
    assert p.soc_gap_fill == "none" and not any(p.fills(s) for s in SIX)     # v3 never fills soil (F-087)
    for s in SIX:
        assert p.rho(s) == sites[s]["root_to_shoot"]
        assert p.vlm(s) == sites[s]["vlm_mm_per_yr"]
        assert p.mstr(s) == tidal[s]["mstr_m"]


def test_params_v4_complete():
    p = PM.Params(CFG / "params_v4.yaml")
    assert p.cf == 0.451 and p.pixel_area == "geodesic_centre_row" and p.soc_unc["mode"] == "maxwell_pi95"
    assert p.same_grid_read == "direct"
    for s in SIX:
        assert p.rho(s) > 0 and p.mstr(s) > 0 and isinstance(p.vlm(s), float)
    with pytest.raises(ValueError):
        p.soc_rel


def _prof(lat_top, h, res=8.983152841195215e-05):
    return {"transform": Affine(res, 0, 88.0, 0, -res, lat_top), "height": h, "crs": None}


def test_legacy_pixel_area_is_the_v3_expression():
    prof = _prof(22.5, 100)
    t = prof["transform"]
    assert PM.pixel_area_ha(prof, "legacy") == (abs(t.a) * 111320) * (abs(t.e) * 111320) / 1e4


def test_geodesic_pixel_area_scales_with_cos_latitude():
    import math
    eq = PM.pixel_area_ha(_prof(0.0 + 8.983152841195215e-05 * 50, 100), "geodesic_centre_row")
    lat22 = PM.pixel_area_ha(_prof(22.0 + 8.983152841195215e-05 * 50, 100), "geodesic_centre_row")
    assert 0.0099 < eq < 0.0100                      # ~10 m x 10 m at the equator
    assert abs(lat22 / eq - math.cos(math.radians(22.0))) < 0.005

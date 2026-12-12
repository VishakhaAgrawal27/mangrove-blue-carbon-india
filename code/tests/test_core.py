"""Offline unit tests for the pure-logic modules (no GEE/GPU/network needed).
Runnable with `pytest` OR directly: `python tests/test_core.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove import indices, geometry                       # noqa: E402
from mangrove.config import load_config                       # noqa: E402
from mangrove.model import vulnerability as V                 # noqa: E402
from mangrove.model.spatial_cv import assign_blocks, block_folds  # noqa: E402
from mangrove.process import tiling, climate_anomaly          # noqa: E402
from mangrove.analysis import carbon, carbon_at_risk          # noqa: E402


def test_indices_known_values():
    assert abs(indices.ndvi(np.array([0.4]), np.array([0.1]))[0] - 0.6) < 1e-9
    assert np.isnan(indices.ndvi(np.array([0.0]), np.array([0.0]))[0])  # 0/0 safe
    out = indices.compute_all(dict(nir=np.array([0.4]), red=np.array([0.1]),
                                   green=np.array([0.2]), blue=np.array([0.05]),
                                   swir1=np.array([0.15]), nir_narrow=np.array([0.42])))
    assert {"NDVI", "EVI", "NDWI", "CMRI", "SAVI", "NDMI", "MVI"} <= set(out)
    # MVI undefined without narrow-NIR
    assert np.isnan(indices.mvi(None, np.array([0.2]), np.array([0.15]))[0])


def test_config_and_geometry():
    cfg = load_config()
    assert cfg.gee_project == "YOUR_GEE_PROJECT_ID"
    assert len(cfg.sites) == 7
    # AGB grouping is PER-SITE for all (leave-site-out validation rejected pooling; see AGB_GROUPING.md):
    # model_group falls back to the site key when pool_with is null.
    assert cfg.site("pichavaram").model_group == "pichavaram"
    assert cfg.site("krishna").model_group == "krishna"
    bb = geometry.buffered_bbox(cfg.site("pichavaram"), 2.0)
    assert bb[0] < cfg.site("pichavaram").bbox[0]             # buffer widened bbox
    assert geometry.bbox_area_km2(bb) > 0


def test_entropy_weights_and_mvi():
    # constant component -> entropy ~1 -> ~0 weight; discriminative -> higher weight
    n = 100
    discr = np.linspace(0, 1, n)
    const = np.full(n, 0.5)
    comps = np.column_stack([discr, const])
    w = V.entropy_weights(comps)
    assert abs(w.sum() - 1.0) < 1e-9
    assert w[0] > w[1]
    mvi, w2 = V.composite_mvi(comps)
    assert mvi.shape == (n,)


def test_cyclone_kde_decreases_with_distance():
    g = np.array([[88.0, 22.0], [89.5, 22.0]])
    t = np.array([[88.0, 22.0]])
    k = V.cyclone_kde(g, t, np.array([100.0]))
    assert k[0] > k[1]                                        # nearer point higher density


def test_theil_sen_and_mk():
    yrs = np.arange(0, 10)
    val = 2.0 * yrs + 1.0
    assert abs(V.theil_sen_slope(yrs, val) - 2.0) < 1e-9
    s, p = V.mann_kendall(val)
    assert s > 0 and p < 0.05


def test_spatial_cv_no_leak():
    lon = np.concatenate([np.full(50, 88.0), np.full(50, 88.5)])
    lat = np.full(100, 22.0)
    blocks = assign_blocks(lon, lat, block_km=5.0)
    assert len(np.unique(blocks)) >= 2
    for tr, te in block_folds(blocks, 5):
        assert set(blocks[tr]).isdisjoint(set(blocks[te]))   # whole-block holdout


def test_quantile_mapping_removes_bias():
    rng = np.random.default_rng(1)
    obs = rng.normal(0, 1, 1000)
    mh = rng.normal(2, 1, 1000)          # model biased +2
    mf = rng.normal(2, 1, 1000)
    corr = climate_anomaly.quantile_map(mh, mf, obs)
    assert abs(np.mean(corr)) < 0.3      # bias largely removed


def test_anomaly_baseline():
    import pandas as pd
    dates = pd.date_range("1991-01-01", "2020-12-01", freq="MS")
    df = pd.DataFrame({"date": dates.astype(str), "sst": 28 + np.sin(np.arange(len(dates)))})
    a = climate_anomaly.annual_anomaly(df, "sst")
    assert abs(a.mean()) < 0.5           # anomalies center near zero over the baseline


def test_tiling_roundtrip():
    stack = np.ones((4, 8, 100, 120), dtype=np.float32)
    patches, coords = tiling.build_sequences(stack, mask_channel=0, patch=64, stride=64)
    assert len(patches) == len(coords) and len(patches) > 0
    assert patches[0].shape == (4, 8, 64, 64)
    # small raster gets padded
    small = np.ones((3, 8, 30, 30), dtype=np.float32)
    p2, _ = tiling.build_sequences(small, 0, patch=64)
    assert p2[0].shape == (3, 8, 64, 64)


def test_carbon_math():
    agb = np.array([100.0])
    soc = np.array([200.0])
    c = carbon.carbon_components(agb, soc, root_to_shoot=0.5)
    assert abs(c["c_agb"][0] - 47.0) < 1e-9
    assert abs(c["c_bgb"][0] - 23.5) < 1e-9
    assert abs(c["c_total"][0] - (47.0 + 23.5 + 200.0)) < 1e-9
    lo, mid, hi = carbon.soc_sensitivity(agb, soc, 0.5, frac=0.1)
    assert lo[0] < mid[0] < hi[0]


def test_carbon_at_risk_ranking():
    recs = [dict(site="a", scenario="ssp585", year=2050, c_current=100, c_projected=50, mvi=0.9),
            dict(site="b", scenario="ssp585", year=2050, c_current=100, c_projected=90, mvi=0.2)]
    df = carbon_at_risk.build_risk_table(recs)
    top = df[df.priority_rank == 1].iloc[0]
    assert top["site"] == "a"            # bigger loss * higher mvi ranks first


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
    return passed == len(fns)


if __name__ == "__main__":
    raise SystemExit(0 if _run_all() else 1)

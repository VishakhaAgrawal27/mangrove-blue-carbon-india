"""Cross-site MVI: a component that is uniform WITHIN each site but varies BETWEEN sites (e.g. climate)
must carry real weight under cross-site pooling — unlike per-site entropy, which zeroes it."""
import numpy as np
import pytest

from mangrove.model import vulnerability as V


def test_crosssite_pooling_gives_within_site_uniform_component_real_weight():
    # 3 sites, 1000 px each. climate = constant within a site, different between sites (0.1/0.5/0.9).
    # slr = the SAME spatial ramp at every site. cyclone = the same constant everywhere (no info).
    clim = np.concatenate([np.full(1000, v) for v in (0.1, 0.5, 0.9)])
    slr = np.tile(np.linspace(0, 1, 1000), 3)
    cyc = np.full(3000, 0.5)
    pooled = np.column_stack([clim, slr, cyc])
    w = V.entropy_weights(pooled)
    wd = dict(zip(["climate", "slr", "cyclone"], w))
    assert abs(sum(w) - 1.0) < 1e-9
    assert wd["climate"] > 0.15          # climate now carries real weight (≈0 under per-site entropy)
    assert wd["cyclone"] < wd["climate"]  # a globally-constant component is least informative


def test_run_all_assembles_crosssite_mvi(tmp_path, monkeypatch):
    pytest.importorskip("rasterio")
    import rasterio
    from rasterio.transform import from_origin
    from mangrove.config import load_config
    from mangrove.state import Manifest
    from mangrove.runners import module3

    monkeypatch.setenv("MANGROVE_PATHS__SCRATCH_ROOT", str(tmp_path))
    cfg = load_config()
    sites = list(cfg.sites)[:2]
    H = W = 10
    prof = {"driver": "GTiff", "height": H, "width": W, "count": 1, "dtype": "float32",
            "crs": rasterio.crs.CRS.from_epsg(4326), "transform": from_origin(80, 20, 0.01, 0.01)}

    def fake_components(cfg_, manifest_, drive_, sk):
        clim = np.full((H, W), 0.2 if sk == sites[0] else 0.8, np.float32)   # differs between sites
        slr = np.linspace(0, 1, H * W).reshape(H, W).astype(np.float32)      # spatially varying
        cyc = np.full((H, W), 0.5, np.float32)
        return {"climate": clim, "slr": slr, "cyclone": cyc}, prof, H, W

    monkeypatch.setattr(module3, "_compute_components", fake_components)

    class StubDrive:
        def push(self, *a, **k): pass
    mf = Manifest(tmp_path / "m.json")
    weights = module3.run_all(cfg, mf, StubDrive(), sites)

    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert weights["climate"] > 0.1                              # climate non-trivial cross-site
    for sk in sites:                                             # each site got an MVI + done marker
        assert mf.is_done(f"P6.mvi.{sk}")
        meta = mf.get(f"P6.mvi.{sk}")["meta"]
        assert meta["weighting_primary"] == "entropy_crosssite"
        assert set(meta["weight_sensitivity"]) == {"entropy", "equal", "pca"}
        assert meta["weights"] == weights                        # SAME weights across sites (consistent)

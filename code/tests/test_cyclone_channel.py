"""The ConvLSTM cyclone channel computes a REAL IBTrACS wind-weighted KDE (not the old zeros placeholder)."""
import numpy as np
import pytest

pytest.importorskip("rasterio")


def test_cyclone_channel_real_kde_nonzero_and_static(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGROVE_PATHS__SCRATCH_ROOT", str(tmp_path))
    import rasterio
    from types import SimpleNamespace
    from mangrove.config import load_config
    from mangrove import artifacts as A
    from mangrove.registry import TEMPORAL_CHANNELS, load_plugins
    load_plugins()
    cfg = load_config()
    sk = list(cfg.sites)[0]
    site = cfg.site(sk)
    cx = 0.5 * (site.bbox[0] + site.bbox[2])
    cy = 0.5 * (site.bbox[1] + site.bbox[3])

    # Fabricate an IBTrACS CSV with tracks AT the site centroid (header + a units row that is skipped).
    basin = cfg.cyclone_basin(site.country)
    ib = cfg.path("data") / "raw" / A.basename("ibtracs", basin=basin)
    ib.parent.mkdir(parents=True, exist_ok=True)
    with open(ib, "w") as f:
        f.write("LAT,LON,WMO_WIND\n")
        f.write("degrees_north,degrees_east,kts\n")     # units row (skiprows=[1])
        for _ in range(5):
            f.write(f"{cy},{cx},100\n")

    H = W = 8
    transform = rasterio.transform.from_origin(cx - 0.04, cy + 0.04, 0.01, 0.01)
    prof = {"transform": transform, "crs": rasterio.crs.CRS.from_epsg(4326),
            "height": H, "width": W, "count": 1, "dtype": "float32"}
    ctx = SimpleNamespace(cfg=cfg, site_key=sk, prof=prof, H=H, W=W,
                          years=[2018, 2019, 2020], drive=None)

    out = TEMPORAL_CHANNELS["cyclone"]().build(ctx)
    assert out.shape == (3, H, W)
    assert out.max() > 0.0                    # REAL KDE — not the old all-zeros placeholder
    assert np.allclose(out[0], out[-1])       # static historical climatology, same every year

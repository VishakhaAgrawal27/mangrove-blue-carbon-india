"""P8 cyclone KDE-vs-STORM cross-check: correlation logic + GeoTIFF point sampling."""
import numpy as np
import pytest

from mangrove.analysis import cyclone_validation as CV


def test_spearman_monotonic():
    rho, _ = CV.spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
    assert rho == pytest.approx(1.0)
    rho2, _ = CV.spearman([1, 2, 3, 4, 5], [50, 40, 30, 20, 10])
    assert rho2 == pytest.approx(-1.0)


def test_kde_vs_storm_ranks_and_rho():
    # perfectly rank-aligned KDE and STORM -> rho ~ 1, ranks match
    kde = {"a": 0.1, "b": 0.5, "c": 0.9, "d": 0.3}
    storm = {"a": 30.0, "b": 55.0, "c": 70.0, "d": 45.0}
    df, rho, p = CV.kde_vs_storm(kde, storm)
    assert set(df["site"]) == {"a", "b", "c", "d"}
    assert rho == pytest.approx(1.0)
    # highest KDE (c) ranks 1 on both axes
    top = df.sort_values("kde_rank").iloc[0]
    assert top["site"] == "c" and top["storm_rank"] == 1.0


def test_kde_vs_storm_handles_too_few_or_nan():
    df, rho, p = CV.kde_vs_storm({"a": 1.0, "b": 2.0}, {"a": 10.0, "b": 20.0})
    assert np.isnan(rho)  # <3 sites -> no rho, but table still returned
    assert len(df) == 2


def test_sample_storm_at_sites(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    tif = tmp_path / "storm.tif"
    data = np.arange(16, dtype="float32").reshape(4, 4)        # values 0..15
    transform = from_origin(88.0, 22.4, 0.1, 0.1)             # west=88, north=22.4, 0.1deg pixels
    with rasterio.open(tif, "w", driver="GTiff", height=4, width=4, count=1,
                       dtype="float32", crs="EPSG:4326", transform=transform) as dst:
        dst.write(data, 1)
    # centre of row 1, col 2 -> lon 88.0+2.5*0.1=88.25, lat 22.4-1.5*0.1=22.25 ; value data[1,2]=6
    got = CV.sample_storm_at_sites(tif, {"x": (88.25, 22.25), "y": (88.05, 22.35)})
    assert got["x"] == pytest.approx(6.0)
    assert got["y"] == pytest.approx(0.0)                     # row0,col0

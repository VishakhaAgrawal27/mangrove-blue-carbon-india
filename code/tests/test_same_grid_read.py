"""F-088: a NaN-bordered map reprojected bilinearly onto its own grid loses its edge pixels; the v4 direct read
returns the map unchanged. Exercised through the _reproj used by the O4/O5 scripts."""
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
agb_correct = pytest.importorskip("agb_correct")


def _write(path, arr, prof):
    with rasterio.open(path, "w", **prof) as d:
        d.write(arr, 1)


@pytest.fixture
def nan_bordered(tmp_path):
    arr = np.full((20, 20), np.nan, np.float32)
    arr[5:15, 5:15] = 10.0                                   # a 10 x 10 patch of "mangrove" inside NaN
    prof = {"driver": "GTiff", "height": 20, "width": 20, "count": 1, "dtype": "float32",
            "crs": "EPSG:4326", "transform": Affine(9e-5, 0, 80.0, 0, -9e-5, 16.0)}
    p = tmp_path / "agb.tif"; _write(p, arr, prof)
    return p, arr, prof


def test_bilinear_same_grid_drops_edge_pixels(nan_bordered, monkeypatch):
    p, arr, prof = nan_bordered
    monkeypatch.setattr(agb_correct, "DIRECT_SAME_GRID", False)
    out = agb_correct._reproj(p, prof)
    assert np.isfinite(out).sum() < np.isfinite(arr).sum()          # edge of the patch lost


def test_direct_same_grid_returns_the_map(nan_bordered, monkeypatch):
    p, arr, prof = nan_bordered
    monkeypatch.setattr(agb_correct, "DIRECT_SAME_GRID", True)
    out = agb_correct._reproj(p, prof)
    assert np.array_equal(np.isnan(out), np.isnan(arr)) and np.array_equal(out[~np.isnan(out)], arr[~np.isnan(arr)])


def test_direct_flag_ignored_on_a_different_grid(nan_bordered, monkeypatch):
    p, arr, prof = nan_bordered
    monkeypatch.setattr(agb_correct, "DIRECT_SAME_GRID", True)
    other = dict(prof, transform=Affine(9e-5, 0, 80.00045, 0, -9e-5, 16.0))   # same size, shifted 5 pixels east
    out = agb_correct._reproj(p, other)
    assert out.shape == arr.shape and np.isfinite(out).sum() > 0

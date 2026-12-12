"""GEE auto-tiles large-AOI exports; the pull path must transparently reassemble the shards into the
single file the pipeline expects (and only when the single object is genuinely absent)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from mangrove.process.raster import reassemble_from_tiles, ensure_local  # noqa: E402


class _FakeDrive:
    """A stand-in Drive backed by a local directory of 'remote' objects."""
    def __init__(self, remote_dir):
        self.rd = Path(remote_dir)
        self.pushed = {}

    def list(self, rel=""):
        return [p.name for p in self.rd.iterdir()]

    def pull(self, rel, local):
        name = Path(rel).name
        src = self.rd / name
        if not src.exists():
            raise FileNotFoundError(rel)            # mimics rclone "directory not found"
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, local)
        return Path(local)

    def push(self, local, rel):
        self.pushed[rel] = Path(local).stat().st_size

    def size(self, rel):
        raise AttributeError


def _write(path, data, x0, y0, res=1.0):
    h, w = data.shape[-2:]
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=data.shape[0],
                       dtype="float32", crs="EPSG:4326", transform=from_origin(x0, y0, res, res)) as d:
        d.write(data.astype("float32"))


def test_reassemble_merges_adjacent_shards(tmp_path):
    remote = tmp_path / "remote"; remote.mkdir()
    # two 2-band shards, horizontally adjacent (left at x=0, right at x=4), 4x4 each -> merged 4x8
    left = np.arange(2 * 4 * 4).reshape(2, 4, 4)
    right = left + 100
    _write(remote / "feat_x_2019-0000000000-0000000000.tif", left, x0=0, y0=4)
    _write(remote / "feat_x_2019-0000000000-0000000004.tif", right, x0=4, y0=4)

    drive = _FakeDrive(remote)
    out = reassemble_from_tiles(drive, "feat_x_2019.tif", tmp_path / "feat_x_2019.tif")
    assert out is not None and out.exists()
    with rasterio.open(out) as s:
        assert s.count == 2 and s.shape == (4, 8)          # bands preserved, widths concatenated


def test_reassemble_returns_none_when_no_shards(tmp_path):
    remote = tmp_path / "remote"; remote.mkdir()
    (remote / "unrelated.tif").write_bytes(b"x")
    assert reassemble_from_tiles(_FakeDrive(remote), "feat_x_2019.tif", tmp_path / "o.tif") is None


def test_ensure_local_falls_back_to_reassembly(tmp_path):
    remote = tmp_path / "remote"; remote.mkdir()
    a = np.ones((1, 4, 4)); b = np.ones((1, 4, 4)) * 2
    _write(remote / "feat_y_2020-0000000000-0000000000.tif", a, x0=0, y0=4)
    _write(remote / "feat_y_2020-0000000000-0000000004.tif", b, x0=4, y0=4)
    drive = _FakeDrive(remote)
    out = ensure_local(drive, "feat_y_2020.tif", tmp_path / "feat_y_2020.tif")   # single absent -> reassemble
    assert Path(out).exists()
    # merged stack is NOT re-uploaded (shards already provide durability; upload too slow)
    assert "feat_y_2020.tif" not in drive.pushed

"""Phase-B / W1 integrity hardening tests.

Locks the correctness guarantees added for the real P4-P8 run on node-local, purgeable scratch:
  * atomic GeoTIFF writes leave no temp turds and a readable file
  * the manifest re-does a truncated artifact instead of trusting it (validate-on-resume)
  * the run-lock enforces one pipeline job at a time (manifest is not concurrency-safe)
  * Drive.verify rejects a size mismatch (verify-before-mark_done contract)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.process.raster import write_geotiff, read_geotiff   # noqa: E402
from mangrove.state import Manifest, RunLock                       # noqa: E402
from mangrove.drive import Drive                                   # noqa: E402


def _profile(h=8, w=8):
    from rasterio.transform import from_origin
    from rasterio.crs import CRS
    return dict(driver="GTiff", height=h, width=w, count=1, dtype="float32",
               crs=CRS.from_epsg(4326), transform=from_origin(79.0, 11.0, 0.001, 0.001), nodata=None)


def test_atomic_write_is_clean_and_readable():
    tmp = Path(tempfile.mkdtemp(prefix="mng_aw_"))
    p = write_geotiff(tmp / "sub" / "m.tif", np.ones((3, 8, 8), "float32"), _profile())
    assert p.exists()
    assert not (p.parent / f".{p.name}.tmp").exists()      # temp cleaned up
    arr, _ = read_geotiff(p)
    assert arr.shape == (3, 8, 8)


def test_manifest_redoes_truncated_artifact():
    tmp = Path(tempfile.mkdtemp(prefix="mng_mf_"))
    m = Manifest(tmp / "manifest.json")
    f = write_geotiff(tmp / "a.tif", np.ones((1, 8, 8), "float32"), _profile())
    m.mark_done("k", path=f, checksum=False)               # records bytes
    assert m.is_done("k")
    with open(f, "ab") as fh:                                # corrupt: change the size
        fh.write(b"junk-bytes-extra")
    assert not m.is_done("k")                                # size mismatch -> redo


def test_run_lock_is_exclusive():
    tmp = Path(tempfile.mkdtemp(prefix="mng_rl_"))
    lock = tmp / ".run.lock"
    with RunLock(lock):
        with pytest.raises(RuntimeError):
            with RunLock(lock):                              # second acquisition must fail fast
                pass
    # released -> can reacquire
    with RunLock(lock):
        pass


def test_drive_verify_size_mismatch():
    tmp = Path(tempfile.mkdtemp(prefix="mng_dv_"))
    local = tmp / "f.bin"
    local.write_bytes(b"x" * 100)

    class StubDrive(Drive):
        def __init__(self, remote_bytes):
            self._rb = remote_bytes                          # skip rclone-present check
        def size(self, remote_rel=""):
            return self._rb

    assert StubDrive(100).verify(local, "f.bin") is True
    assert StubDrive(99).verify(local, "f.bin") is False     # partial upload rejected
    assert StubDrive(None).verify(local, "f.bin") is False   # absent rejected
    assert StubDrive(100).verify(tmp / "missing", "x") is False


def test_ensure_local_disk_guard_blocks_oversized_pull():
    from mangrove.process.raster import ensure_local
    from mangrove.errors import DiskSpaceError
    tmp = Path(tempfile.mkdtemp(prefix="mng_dg_"))

    class HugeDrive:
        def size(self, rel):
            return 10 ** 18                                  # 1 EB > any real free space
        def pull(self, rel, local):
            raise AssertionError("pull must not happen when the guard trips")

    with pytest.raises(DiskSpaceError):
        ensure_local(HugeDrive(), "x.tif", tmp / "x.tif")


def test_ensure_local_skips_guard_without_size():
    """A drive stub lacking size() (or returning None) must not block the pull (best-effort guard)."""
    from mangrove.process.raster import ensure_local
    tmp = Path(tempfile.mkdtemp(prefix="mng_ng_"))

    class NoSizeDrive:
        def pull(self, rel, local):
            Path(local).write_text("ok")
            return Path(local)

    out = ensure_local(NoSizeDrive(), "x.txt", tmp / "x.txt")
    assert out.exists()


def test_eviction_only_deletes_drive_verified():
    """Adaptive eviction must NEVER delete a local raw file that is not confirmed durable on Drive."""
    from mangrove.runners.modelling import evict_site_raw
    tmp = Path(tempfile.mkdtemp(prefix="mng_ev_"))
    raw = tmp / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "feat_s2_coringa_2020.tif").write_text("a" * 100)   # will be verified -> evicted
    (raw / "feat_ls_coringa_2005.tif").write_text("b" * 50)    # unverified -> kept
    (raw / "fabdem_coringa.tif").write_text("c" * 10)          # unverified -> kept

    class FakeCfg:
        def path(self, k):
            return tmp / "data" if k == "data" else tmp / k

    class FakeDrive:
        def verify(self, local, rel):
            return rel == "feat_s2_coringa_2020.tif"

    freed, kept = evict_site_raw(FakeCfg(), FakeDrive(), "coringa")
    assert not (raw / "feat_s2_coringa_2020.tif").exists()     # verified durable -> deleted
    assert (raw / "feat_ls_coringa_2005.tif").exists()         # unverified -> KEPT
    assert (raw / "fabdem_coringa.tif").exists()               # unverified -> KEPT
    assert freed == 100 and kept == 2


def test_push_manual_backs_up_to_drive():
    """Every P3 manual source must push its outputs to Drive (data-residency); a failed push is
    isolated (returns the subset that succeeded), never aborting the download loop."""
    from mangrove.download.manual._http import push_manual
    tmp = Path(tempfile.mkdtemp(prefix="mng_pm_"))
    f1 = tmp / "a.nc"; f1.write_text("x")
    f2 = tmp / "b.nc"; f2.write_text("y")

    class StubDrive:
        def __init__(self): self.calls = []
        def push(self, local, rel, verify=True): self.calls.append(rel)

    d = StubDrive()
    assert push_manual(d, [f1, f2], subdir="cmip6") == ["cmip6/a.nc", "cmip6/b.nc"]
    assert push_manual(d, [f1]) == ["a.nc"]                     # flat at root when no subdir

    class FailDrive:
        def push(self, *a, **k): raise RuntimeError("network down")

    assert push_manual(FailDrive(), [f1], subdir="x") == []     # failure isolated

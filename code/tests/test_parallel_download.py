"""Concurrency safety for parallel P3 downloads: thread-safe Manifest + download_many failover."""
import threading
import time
from pathlib import Path

from mangrove.state import Manifest
from mangrove.download.manual import _http


def test_manifest_thread_safe_under_concurrent_writers(tmp_path):
    """Many threads marking distinct keys must not corrupt the manifest or lose any entry."""
    mf = Manifest(tmp_path / "manifest.json")
    n = 200

    def writer(i):
        if i % 2:
            mf.mark_done(f"k{i}", produced_by="t", checksum=False)
        else:
            mf.mark_failed(f"k{i}", "err")

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # all entries present, file is valid JSON, reloadable
    assert len(mf.all()) == n
    reloaded = Manifest(tmp_path / "manifest.json")
    assert len(reloaded.all()) == n
    assert all(f"k{i}" in reloaded.all() for i in range(n))


def test_download_many_parallel_failover_and_serial_manifest(tmp_path, monkeypatch):
    """download_many: runs concurrently, fails over to a working mirror, and records every result
    exactly once. Manifest writes happen in the main thread (single-writer)."""
    active = {"now": 0, "max": 0}
    lock = threading.Lock()

    def fake_download(url, dest, **kw):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        time.sleep(0.05)                       # hold the slot so concurrency is observable
        with lock:
            active["now"] -= 1
        if "deadnode" in url:                  # first mirror always fails -> exercise failover
            from mangrove.errors import DownloadError
            raise DownloadError(f"HTTP 000 for {url}")
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"x" * 2048)
        return Path(dest)

    pushed = []
    monkeypatch.setattr(_http, "download_file", fake_download)
    monkeypatch.setattr(_http, "push_manual", lambda drive, files, subdir="": pushed.extend(files))

    mf = Manifest(tmp_path / "m.json")
    # 10 files; each has a dead mirror first then a good one (failover must pick the good one)
    tasks = [(f"key{i}", [f"http://deadnode/{i}.nc", f"http://good/{i}.nc"],
              tmp_path / f"f{i}.nc") for i in range(10)]
    ok = _http.download_many(tasks, mf, drive=None, subdir="x", expect_min_bytes=1,
                             produced_by="test", workers=4)

    assert len(ok) == 10                       # all recovered via failover
    assert active["max"] >= 2                  # genuinely ran in parallel
    assert len(pushed) == 10                   # each pushed to Drive once
    done = [k for k, v in mf.all().items() if v.get("status") == "done"]
    assert len(done) == 10                     # each marked done exactly once
    # the recorded url is the WORKING mirror, not the dead one
    assert all(mf.get(f"key{i}")["meta"]["url"] == f"http://good/{i}.nc" for i in range(10))


def test_download_many_all_mirrors_fail_marks_failed(tmp_path, monkeypatch):
    from mangrove.errors import DownloadError

    def always_fail(url, dest, **kw):
        raise DownloadError(f"HTTP 500 for {url}")

    monkeypatch.setattr(_http, "download_file", always_fail)
    monkeypatch.setattr(_http, "push_manual", lambda *a, **k: [])
    mf = Manifest(tmp_path / "m.json")
    tasks = [("k1", ["http://a/1.nc", "http://b/1.nc"], tmp_path / "1.nc")]
    ok = _http.download_many(tasks, mf, drive=None, subdir="x", expect_min_bytes=1)
    assert ok == []
    assert mf.get("k1")["status"] == "failed"

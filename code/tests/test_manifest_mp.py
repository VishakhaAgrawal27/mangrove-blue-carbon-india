"""Cross-process manifest safety: when several jobs (e.g. the 4-GPU P7 fan-out) write the SAME
manifest concurrently, each writer must flock + reload-from-disk so none clobbers another's entries."""
import json

from mangrove.state import Manifest


def test_single_process_default_unchanged(tmp_path):
    m = Manifest(tmp_path / "m.json")          # default: in-process only
    assert m._lockfd is None
    m.mark_done("a", produced_by="t")
    assert json.loads((tmp_path / "m.json").read_text())["a"]["status"] == "done"


def test_concurrent_writers_do_not_clobber(tmp_path):
    p = tmp_path / "m.json"
    # two independent Manifest handles on the SAME file, both multiprocess (simulates 2 GPU jobs)
    m1 = Manifest(p, multiprocess=True)
    m2 = Manifest(p, multiprocess=True)
    m1.mark_done("sundarbans", produced_by="gpu0")
    m2.mark_done("kachchh", produced_by="gpu1")     # must reload + see sundarbans before saving
    m1.mark_failed("coringa", "boom")
    on_disk = json.loads(p.read_text())
    # all three survive — no last-writer-wins clobber
    assert set(on_disk) == {"sundarbans", "kachchh", "coringa"}
    assert on_disk["kachchh"]["status"] == "done"
    assert on_disk["coringa"]["status"] == "failed"

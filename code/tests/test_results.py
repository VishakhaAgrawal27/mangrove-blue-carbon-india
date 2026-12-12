"""The results-management framework: experiment records are file-based, append-only, carry config +
versions + provenance, store metrics reproducibly, preserve history, and prevent silent overwrite."""
import csv
import json
from types import SimpleNamespace

import pytest

from mangrove.results import ExperimentLog, make_run_id


class _Cfg:
    """Minimal cfg stub exposing path() + raw, like the real Config."""
    def __init__(self, root):
        self._root = root
        self.raw = {"sites": {"coringa": {}}, "time": {"s2_end": 2025}}

    def path(self, cat):
        p = self._root / cat
        p.mkdir(parents=True, exist_ok=True)
        return p


@pytest.fixture
def cfg(tmp_path):
    return _Cfg(tmp_path)


def test_run_id_is_sortable_and_descriptive():
    rid = make_run_id(["P4", "P5"])
    assert rid.endswith("_P4-P5") and "T" in rid


def test_record_lifecycle_and_history(cfg):
    elog = ExperimentLog(cfg)
    rid = "20260617T0000Z_P4"
    d = elog.start_run(rid, phases=["P4"], sites=["coringa"], params={"a": 1})
    assert (d / "run.json").exists() and (d / "config.yaml").exists()
    rec = json.loads((d / "run.json").read_text())
    assert rec["status"] == "running" and rec["params"] == {"a": 1}
    assert "python" in rec["software"] and rec["code_version"]          # versions captured

    elog.record_metric(rid, "module1", {"OA": 0.997, "Kappa": 0.99}, site="coringa")
    elog.record_output(rid, "extent", d / "run.json", site="coringa", hash_it=True)
    elog.finish_run(rid)

    rec = json.loads((d / "run.json").read_text())
    assert rec["status"] == "done" and rec["ended"]
    assert any(m["metric"] == "OA" for m in rec["metrics"])
    assert rec["outputs"][0]["sha256"]                                  # provenance hash present

    # global metrics store + index both populated (cross-run comparison/audit)
    store = list(csv.DictReader(open(cfg.path("outputs") / "metrics" / "metrics.csv")))
    assert any(r["metric"] == "OA" and r["run_id"] == rid for r in store)
    idx = list(csv.DictReader(open(cfg.path("outputs") / "experiments" / "index.csv")))
    assert idx[-1]["run_id"] == rid


def test_history_preserved_across_runs(cfg):
    elog = ExperimentLog(cfg)
    for rid in ("20260617T0001Z_P4", "20260617T0002Z_P4"):
        elog.start_run(rid, phases=["P4"], sites=["coringa"])
        elog.record_metric(rid, "module1", {"OA": 0.9}, site="coringa")
        elog.finish_run(rid)
    idx = list(csv.DictReader(open(cfg.path("outputs") / "experiments" / "index.csv")))
    assert len(idx) == 2                       # both runs preserved, none overwritten
    assert (cfg.path("outputs") / "experiments" / "20260617T0001Z_P4" / "run.json").exists()

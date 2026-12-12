"""The auto-report is generated from recorded data (experiments + metrics + outputs tree), so documents
stay consistent with what the code produced."""
import json
from pathlib import Path

import pytest

from mangrove.results import ExperimentLog
from mangrove.report import generate_report


class _Cfg:
    def __init__(self, root):
        self._root = root
        self.raw = {"sites": {"coringa": {}}, "time": {"s2_end": 2025}}

    def path(self, cat):
        p = self._root / cat
        p.mkdir(parents=True, exist_ok=True)
        return p


def test_report_built_from_records(tmp_path):
    cfg = _Cfg(tmp_path)
    # a recorded run with one metric + a produced output file
    elog = ExperimentLog(cfg)
    rid = "20260617T0000Z_P4"
    elog.start_run(rid, phases=["P4"], sites=["coringa"])
    (cfg.path("outputs") / "extent").mkdir(exist_ok=True)
    (cfg.path("outputs") / "extent" / "extent_coringa_2025.tif").write_bytes(b"x")
    elog.record_metric(rid, "module1", {"OA": 0.997}, site="coringa")
    elog.finish_run(rid)

    out = generate_report(cfg)
    assert out.exists()
    text = out.read_text()
    assert rid in text and "Evaluation metrics" in text and "OA" in text
    assert "extent" in text          # inventory picked up the produced file

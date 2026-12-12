#!/usr/bin/env python
"""Backfill an experiment record from the live manifest — so runs that completed BEFORE the pipeline
was wired to ``mangrove.results`` (e.g. the current fan-out) still get a traceable, reproducible record.

Reads ``data/manifest.json``, registers the produced outputs + extracts the recorded metrics (extent
OA/Kappa/F1, AGB CV R²/RMSE, MVI cross-site weights) into an experiment record under
``outputs/experiments/<run_id>/`` + the global metrics store. Idempotent per run_id.

  python scripts/record_experiment.py --phases P4 P5 P6 --run-id 20260617T2330Z_P4-P5-P6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config                                  # noqa: E402
from mangrove.results import make_run_id, record_run_from_manifest        # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", default=["P4", "P5", "P6"])
    ap.add_argument("--sites", nargs="+", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--config-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config_dir); cfg.ensure_dirs()
    sites = args.sites or list(cfg.sites)
    run_id = args.run_id or make_run_id(args.phases)
    record_run_from_manifest(cfg, run_id, args.phases, sites,
                             params={"source": "backfill_from_manifest"}, status="recorded")
    print(f"recorded experiment {run_id} -> outputs/experiments/{run_id}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

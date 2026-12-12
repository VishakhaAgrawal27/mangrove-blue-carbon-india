#!/usr/bin/env python
"""P8 cyclone cross-check (manuscript validation): rank-correlate our IBTrACS wind-weighted cyclone-KDE
exposure against the STORM synthetic-track return-period wind surface, across the study sites.

  python scripts/run_cyclone_validation.py            # all sites, present-climate 100-yr RP
  python scripts/run_cyclone_validation.py --rp 50

Downloads the one ~17 MB STORM GeoTIFF on demand (pushed to Drive) and writes
outputs/cyclone_kde_vs_storm.csv + a Spearman rho. ADDITIVE: feeds nothing in the MVI or projection.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config                          # noqa: E402
from mangrove.drive import Drive                                 # noqa: E402
from mangrove.logging_utils import setup_logging, get_logger     # noqa: E402
from mangrove.state import Manifest                              # noqa: E402
from mangrove.analysis.cyclone_validation import run_validation  # noqa: E402

log = get_logger("cyclone_validation_cli")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", default=None)
    ap.add_argument("--rp", type=int, default=None, help="STORM return period in years (default cfg=100)")
    ap.add_argument("--config-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config_dir); cfg.ensure_dirs()
    setup_logging(cfg.path("logs"), run_name="cyclone_validation")
    drive = Drive(cfg.drive_remote, cfg.drive_root)
    manifest = Manifest(cfg.path("data") / "manifest.json")
    res = run_validation(cfg, manifest, drive, sites=args.sites, rp=args.rp)
    log.info("cyclone KDE-vs-STORM: Spearman rho=%.3f (p=%.3f) over %d sites -> %s",
             res["spearman_rho"], res["p_value"], res["n_sites"], res["csv"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

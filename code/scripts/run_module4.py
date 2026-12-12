#!/usr/bin/env python
"""Module 4 entry point (used by slurm/gpu_convlstm.sbatch).

Delegates to runners.module4 (assemble tensor -> train ConvLSTM, resume-safe -> project under
CMIP6 scenarios). Idempotent: skips if the final model + projections already exist.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config                       # noqa: E402
from mangrove.drive import Drive                               # noqa: E402
from mangrove.logging_utils import setup_logging, get_logger   # noqa: E402
from mangrove.state import Manifest                            # noqa: E402
from mangrove.errors import MangroveError                      # noqa: E402
from mangrove.runners import module4                           # noqa: E402

log = get_logger("module4_cli")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--train", action="store_true", default=True)
    ap.add_argument("--no-train", dest="train", action="store_false")
    ap.add_argument("--project", action="store_true", default=True)
    ap.add_argument("--no-project", dest="project", action="store_false")
    ap.add_argument("--project-years", nargs="+", type=int, default=None)
    ap.add_argument("--config-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config_dir)
    cfg.ensure_dirs()
    setup_logging(cfg.path("logs"), run_name=f"module4_{args.site}")
    if args.project_years:
        cfg.raw["time"]["projection_years"] = args.project_years
    drive = Drive(cfg.drive_remote, cfg.drive_root)
    manifest = Manifest(cfg.path("data") / "manifest.json")
    try:
        results = module4.run(cfg, manifest, drive, args.site,
                              train=args.train, project=args.project)
        log.info("Module 4 complete for %s: %d projection maps", args.site, len(results or {}))
        return 0
    except MangroveError as e:
        log.error("%s\n  HINT: %s", e.message, e.hint or "")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

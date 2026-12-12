#!/usr/bin/env python
"""Generate the auto-results report from recorded experiments + metrics + the outputs tree.

  python scripts/make_report.py                  # latest recorded run
  python scripts/make_report.py --run-id <id>    # a specific run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config       # noqa: E402
from mangrove.report import generate_report   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--config-dir", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config_dir); cfg.ensure_dirs()
    out = generate_report(cfg, run_id=args.run_id)
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

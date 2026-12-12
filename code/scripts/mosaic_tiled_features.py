#!/usr/bin/env python
"""Reassemble GEE-tiled feature stacks into single files on Drive.

Earth Engine auto-tiles large-AOI exports (Sundarbans, Kachchh) into <stem>-NNNN-NNNN.tif shards; the
pipeline expects one file per (site, year). This pulls the shards, rasterio-merges them, pushes the
single merged file back to Drive, and verifies band count + shape. Idempotent (skips if single exists).

  python scripts/mosaic_tiled_features.py --sites sundarbans kachchh
  python scripts/mosaic_tiled_features.py --sites sundarbans --years 2019   # one, for validation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rasterio                                                  # noqa: E402

from mangrove.config import load_config                          # noqa: E402
from mangrove.drive import Drive                                 # noqa: E402
from mangrove import artifacts as A                              # noqa: E402
from mangrove.process.raster import reassemble_from_tiles        # noqa: E402
from mangrove.logging_utils import get_logger                    # noqa: E402

log = get_logger("mosaic_tiles")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", required=True)
    ap.add_argument("--years", nargs="+", type=int, default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config_dir); cfg.ensure_dirs()
    drive = Drive(cfg.drive_remote, cfg.drive_root)
    years = args.years or list(range(cfg.raw["time"]["s2_start"], cfg.raw["time"]["s2_end"] + 1))

    n_ok = n_skip = n_fail = 0
    for site in args.sites:
        for year in years:
            remote = A.remote_rel("feat_s2", cfg=cfg, site=site, year=year)
            local = A.local("feat_s2", cfg, site=site, year=year)
            if drive.exists(remote):
                log.info("%s %d: single file already on Drive -> skip", site, year); n_skip += 1
                continue
            merged = reassemble_from_tiles(drive, remote, local)
            if merged is None:
                log.warning("%s %d: no shards found", site, year); n_fail += 1
                continue
            with rasterio.open(merged) as s:
                bands, h, w = s.count, s.height, s.width
            if not args.no_push:
                drive.push(merged, remote)
            log.info("%s %d: merged -> %d bands, %dx%d %s", site, year, bands, h, w,
                     "(pushed)" if not args.no_push else "(local only)")
            n_ok += 1
    print(f"mosaic done: {n_ok} merged, {n_skip} already-single, {n_fail} no-shards")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

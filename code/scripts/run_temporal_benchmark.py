#!/usr/bin/env python
"""Temporal-model benchmark (manuscript table): ConvLSTM vs SimVP / PredRNN + persistence.

Assembles a site's Module-4 tensor exactly as the projection run does, builds the same patch split,
trains each model on train / evaluates on the held-out tail, and writes a comparison CSV (RMSE / MAE /
bias / NSE / n_params) to outputs/ + Drive. ADDITIVE: does not touch the primary projection run.

  python scripts/run_temporal_benchmark.py --site sundarbans --models convlstm simvp predrnn

Run on a GPU (slurm/gpu_convlstm.sbatch-style) for real sites; ConvLSTM stays the primary model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np                                              # noqa: E402

from mangrove.config import load_config                          # noqa: E402
from mangrove.drive import Drive                                 # noqa: E402
from mangrove.logging_utils import setup_logging, get_logger     # noqa: E402
from mangrove.state import Manifest                              # noqa: E402
from mangrove.runners import module4                             # noqa: E402
from mangrove.process import tiling                              # noqa: E402
from mangrove.analysis.temporal_benchmark import benchmark_models  # noqa: E402

log = get_logger("temporal_benchmark_cli")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--models", nargs="+", default=["convlstm", "simvp", "predrnn"])
    ap.add_argument("--config-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config_dir)
    cfg.ensure_dirs()
    setup_logging(cfg.path("logs"), run_name=f"tbench_{args.site}")
    drive = Drive(cfg.drive_remote, cfg.drive_root)
    manifest = Manifest(cfg.path("data") / "manifest.json")

    stack, years, prof = module4.assemble_tensor(cfg, manifest, drive, args.site)
    cfg4 = cfg.raw["model"]["convlstm"]
    patches, _ = tiling.build_sequences(stack, mask_channel=0, patch=cfg4["patch"])
    if not patches:
        log.error("no valid patches for %s", args.site)
        return 3
    X = np.stack(patches)
    y_agb = X[:, -1, 0:1]
    y_mask = (X[:, -1, 0:1] > 0).astype("float32")
    Xin = X[:, :-1]

    df = benchmark_models(Xin, y_agb, y_mask, model_names=args.models,
                          model_cfg=cfg4, in_ch=stack.shape[1])
    out = cfg.path("outputs"); out.mkdir(parents=True, exist_ok=True)
    csv = out / f"temporal_benchmark_{args.site}.csv"
    df.to_csv(csv, index=False)
    try:
        drive.push(csv, f"outputs/temporal_benchmark_{args.site}.csv")
    except Exception as e:  # noqa: BLE001
        log.warning("drive push failed (non-fatal): %s", e)
    log.info("temporal benchmark for %s:\n%s", args.site, df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

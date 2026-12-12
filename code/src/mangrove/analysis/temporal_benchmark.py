"""Temporal-model benchmark — the manuscript comparison the SCIENCE_VALIDATION follow-up requires:
ConvLSTM (primary/novel) vs SimVP and PredRNN (modern baselines), on the SAME held-out split, plus the
naive persistence baseline. Reports RMSE / MAE / bias / NSE on valid (mangrove) pixels.

NSE (Nash-Sutcliffe efficiency) is reported deliberately: GreenEarthNet (Benson et al., CVPR 2024)
ranks vegetation forecasters by NSE (there, plain ConvLSTM scored -0.13), so reporting NSE makes our
numbers directly comparable to the published benchmark.

ADDITIVE / on-demand: this trains nothing in the main projection path. It is invoked by
scripts/run_temporal_benchmark.py to produce the comparison table; the primary ConvLSTM projection
(module4) is unchanged.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from ..registry import TEMPORAL_MODELS, load_plugins

log = get_logger("temporal_benchmark")


def skill_metrics(y_true, y_pred, valid) -> dict:
    """Standard regression skill on valid pixels. NSE = 1 - SSE/variance (1=perfect, <0=worse than mean)."""
    yt = np.asarray(y_true, float)[valid]
    yp = np.asarray(y_pred, float)[valid]
    if yt.size == 0:
        return {"rmse": np.nan, "mae": np.nan, "bias": np.nan, "nse": np.nan, "n": 0}
    err = yp - yt
    denom = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "nse": float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else np.nan,
        "n": int(yt.size),
    }


def benchmark_models(Xin, y_agb, y_mask, *, model_names, model_cfg, in_ch,
                     split_frac=0.8, ckpt_dir=None) -> pd.DataFrame:
    """Train each named temporal model on the first split_frac of the patches, evaluate on the rest.
    Returns a tidy DataFrame (one row per model + a 'persistence' row), sorted best-NSE first."""
    load_plugins()
    n = len(Xin)
    cut = max(1, int(split_frac * n))
    Xtr, Xte = Xin[:cut], Xin[cut:]
    ytr_a, yte_a = y_agb[:cut], y_agb[cut:]
    ytr_m, yte_m = y_mask[:cut], y_mask[cut:]
    valid = (np.asarray(yte_m)[:, 0] > 0.5)

    rows = []
    # naive persistence: predict target AGB = last observed AGB frame (channel 0 of the last input step)
    persist = np.asarray(Xte)[:, -1, 0:1]
    rows.append({"model": "persistence", "n_params": 0,
                 **skill_metrics(yte_a[:, 0], persist[:, 0], valid)})

    tmp = ckpt_dir or tempfile.mkdtemp()
    for name in model_names:
        tm = TEMPORAL_MODELS[name]()
        model = tm.build(in_ch=in_ch, model_cfg=model_cfg)
        n_params = int(sum(p.numel() for p in model.parameters()))
        tr = tm.dataset(Xtr, ytr_a, ytr_m)
        va = tm.dataset(Xte, yte_a, yte_m)
        tm.train(model, tr, va, ckpt_path=os.path.join(tmp, f"{name}.pt"),
                 model_cfg=model_cfg, drive=None, drive_rel=None)
        pa, _ = tm.predict(model, Xte)
        rows.append({"model": name, "n_params": n_params,
                     **skill_metrics(yte_a[:, 0], pa[:, 0], valid)})
        log.info("benchmark %-9s rmse=%.3f mae=%.3f nse=%.3f params=%d",
                 name, rows[-1]["rmse"], rows[-1]["mae"], rows[-1]["nse"], n_params)

    df = pd.DataFrame(rows, columns=["model", "rmse", "mae", "bias", "nse", "n", "n_params"])
    return df.sort_values("nse", ascending=False, na_position="last").reset_index(drop=True)

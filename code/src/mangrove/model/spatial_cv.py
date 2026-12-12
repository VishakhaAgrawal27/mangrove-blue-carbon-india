"""Spatial-block cross-validation (Ploton 2020).

Random CV inflates biomass-model accuracy 2-3x because nearby footprints leak between
train/test. We assign each sample to a square block of `block_km` and hold out whole blocks.
Pure numpy — unit-testable.
"""
from __future__ import annotations

import numpy as np


def assign_blocks(lon: np.ndarray, lat: np.ndarray, block_km: float = 5.0) -> np.ndarray:
    """Integer block id per sample from a `block_km` grid in approximate km space."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    latc = np.nanmean(lat)
    x_km = lon * 111.320 * np.cos(np.radians(latc))
    y_km = lat * 110.574
    bx = np.floor((x_km - np.nanmin(x_km)) / block_km).astype(int)
    by = np.floor((y_km - np.nanmin(y_km)) / block_km).astype(int)
    nbx = bx.max() + 1 if bx.size else 1
    return by * nbx + bx


def block_folds(block_ids: np.ndarray, n_folds: int = 5, seed: int = 42):
    """Yield (train_idx, test_idx) holding out whole blocks per fold.

    Degenerate-site fallback (e.g. Pichavaram, 11 km^2): if there are fewer than 2 spatial
    blocks, spatial CV cannot separate train/test, so we fall back to random row-level KFold
    and log a warning (the result is no longer leakage-free; reported as such)."""
    from ..logging_utils import get_logger
    log = get_logger("spatial_cv")
    block_ids = np.asarray(block_ids)
    uniq = np.unique(block_ids)
    n = len(block_ids)
    if len(uniq) < 2:
        log.warning("only %d spatial block(s) for %d samples -> falling back to RANDOM %d-fold "
                    "(NOT leakage-free; site too small for spatial blocking)", len(uniq), n, n_folds)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(n)
        for f in range(min(n_folds, n)):
            test = idx[f::n_folds]
            train = np.setdiff1d(idx, test)
            if test.size and train.size:
                yield train, test
        return
    eff_folds = min(n_folds, len(uniq))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of_block = {b: i % eff_folds for i, b in enumerate(uniq)}
    block_fold = np.array([fold_of_block[b] for b in block_ids])
    for f in range(eff_folds):
        test = np.where(block_fold == f)[0]
        train = np.where(block_fold != f)[0]
        if test.size and train.size:
            yield train, test

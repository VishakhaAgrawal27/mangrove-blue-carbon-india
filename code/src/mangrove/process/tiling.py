"""Tensor tiling for the ConvLSTM.

Builds (T, C, H, W) sequences by cutting each site's per-year channel rasters into
overlapping 64x64 patches. Pure numpy — unit-testable. Patches whose mangrove-mask
fraction is below `min_valid_frac` are dropped (mostly-empty tiles waste the model).
"""
from __future__ import annotations

import numpy as np


def tile_indices(h: int, w: int, patch: int, stride: int | None = None):
    """Yield (row0, col0) top-left corners covering an (h,w) grid, clamped to edges."""
    stride = stride or patch
    rows = list(range(0, max(h - patch, 0) + 1, stride))
    cols = list(range(0, max(w - patch, 0) + 1, stride))
    if rows and rows[-1] != h - patch and h >= patch:
        rows.append(h - patch)
    if cols and cols[-1] != w - patch and w >= patch:
        cols.append(w - patch)
    if not rows:
        rows = [0]
    if not cols:
        cols = [0]
    for r in rows:
        for c in cols:
            yield r, c


def build_sequences(stack: np.ndarray, mask_channel: int, patch: int = 64,
                    stride: int | None = None, min_valid_frac: float = 0.05):
    """stack: (T, C, H, W). Returns (patches, coords) where patches is a list of
    (T, C, patch, patch) arrays and coords the (row0,col0) of each kept patch.

    Patches are kept if the *last timestep's* mask channel has >= min_valid_frac coverage.
    Edge patches are zero-padded if the raster is smaller than `patch`.
    """
    if stack.ndim != 4:
        raise ValueError(f"expected (T,C,H,W), got shape {stack.shape}")
    T, C, H, W = stack.shape
    if H < patch or W < patch:
        pad = np.zeros((T, C, max(H, patch), max(W, patch)), dtype=stack.dtype)
        pad[:, :, :H, :W] = stack
        stack, H, W = pad, pad.shape[2], pad.shape[3]
    patches, coords = [], []
    for r, c in tile_indices(H, W, patch, stride):
        sub = stack[:, :, r:r + patch, c:c + patch]
        valid = np.nanmean((sub[-1, mask_channel] > 0).astype(float))
        if valid >= min_valid_frac:
            patches.append(np.nan_to_num(sub, nan=0.0).astype(np.float32))
            coords.append((r, c))
    return patches, coords


def reassemble(patches, coords, T: int, C: int, H: int, W: int, patch: int = 64):
    """Average-blend patches back into a full (C,H,W) map for a single timestep slice.
    `patches` here are (C, patch, patch) single-timestep predictions."""
    out = np.zeros((C, H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    for p, (r, c) in zip(patches, coords):
        rr, cc = min(patch, H - r), min(patch, W - c)
        out[:, r:r + rr, c:c + cc] += p[:, :rr, :cc]
        wsum[r:r + rr, c:c + cc] += 1.0
    wsum = np.where(wsum == 0, 1.0, wsum)
    return out / wsum

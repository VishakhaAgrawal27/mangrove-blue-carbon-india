"""Wall-to-wall model application over raster feature stacks.

Reads a multi-band feature GeoTIFF (bands in a known order), flattens to (pixels, features),
applies a trained sklearn classifier / AGB ensemble, and reshapes the prediction back to a
2-D map. Handles nodata/NaN per pixel (predicts only on fully-valid pixels; others -> NaN).
Operates on real exported feature rasters and the trained model objects.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..logging_utils import get_logger

log = get_logger("inference")

AGB_MAX_MG_HA = 1000.0   # physical upper bound for mangrove above-ground biomass (clip ensemble outliers)


def _flatten(stack: np.ndarray, feature_index: list[int] | None = None):
    """stack: (C,H,W) -> (H*W, n_feat) plus a validity mask of fully-finite pixels."""
    if stack.ndim != 3:
        raise ValueError(f"expected (C,H,W), got {stack.shape}")
    C, H, W = stack.shape
    if feature_index is not None:
        stack = stack[feature_index]
    flat = stack.reshape(stack.shape[0], -1).T            # (H*W, n_feat)
    valid = np.all(np.isfinite(flat), axis=1)
    return flat, valid, (H, W)


def classify_raster(bundle: dict, stack: np.ndarray,
                    feature_index: list[int] | None = None) -> np.ndarray:
    """Apply a Module-1 RF bundle ({'clf','features'}) -> (H,W) class map (NaN where invalid)."""
    flat, valid, (H, W) = _flatten(stack, feature_index)
    out = np.full(flat.shape[0], np.nan, dtype=np.float32)
    if valid.any():
        out[valid] = bundle["clf"].predict(flat[valid]).astype(np.float32)
    return out.reshape(H, W)


def agb_raster(result, stack: np.ndarray, feature_index: list[int] | None = None):
    """Apply AGB ensemble -> (agb_map, spread_map), both (H,W) with NaN where invalid."""
    from ..model.agb_ensemble import predict_agb
    flat, valid, (H, W) = _flatten(stack, feature_index)
    agb = np.full(flat.shape[0], np.nan, dtype=np.float32)
    spr = np.full(flat.shape[0], np.nan, dtype=np.float32)
    if valid.any():
        m, s = predict_agb(result, flat[valid])
        # Bound to a physical AGB range: the stacking ensemble can extrapolate to absurd values on a
        # few out-of-distribution pixels (observed ~ -6e13 Mg/ha). Biomass is non-negative and mangrove
        # AGB does not exceed ~1000 Mg/ha, so clip — otherwise these outliers corrupt carbon + stats.
        agb[valid] = np.clip(m, 0.0, AGB_MAX_MG_HA).astype(np.float32)
        spr[valid] = np.clip(s, 0.0, AGB_MAX_MG_HA).astype(np.float32)
    return agb.reshape(H, W), spr.reshape(H, W)


def apply_windowed(src_path, block_fn, n_out: int, *, target_block_bytes: float = 1.5e9):
    """Read a (C,H,W) raster from disk in ROW-BLOCKS and apply ``block_fn(block_CHW) -> (n_out,bh,W)``,
    assembling a full (n_out,H,W) result. The 32-band feature stack is NEVER fully resident — peak memory
    is ~one block — so the largest sites (Sundarbans ~20 GB stack) fit in any reasonable allocation
    instead of OOM-killing on a full read. Returns (out, profile). Equivalent result to reading the whole
    stack and predicting once (block boundaries don't affect per-pixel models)."""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(src_path) as src:
        C, H, W = src.count, src.height, src.width
        block_rows = max(64, min(H, int(target_block_bytes / max(1, W * C * 4))))
        out = np.full((n_out, H, W), np.nan, dtype=np.float32)
        prof = src.profile
        for r0 in range(0, H, block_rows):
            bh = min(block_rows, H - r0)
            block = src.read(window=Window(0, r0, W, bh)).astype(np.float32)   # (C, bh, W)
            res = np.asarray(block_fn(block), dtype=np.float32)
            out[:, r0:r0 + bh, :] = res.reshape(n_out, bh, W)
            del block, res
    log.info("windowed inference over %s: %d blocks of ~%d rows (%dx%d)", Path(src_path).name,
             -(-H // block_rows), block_rows, H, W)
    return out, prof


def apply_mask(value_map: np.ndarray, mask_map: np.ndarray, mask_value=1) -> np.ndarray:
    """Keep value_map only where mask==mask_value, else NaN."""
    m = np.asarray(mask_map)
    out = np.where(np.isclose(m, mask_value), value_map, np.nan)
    return out.astype(np.float32)


def density_from_ndvi(ndvi: np.ndarray, t_open=0.3, t_mod=0.5, t_dense=0.7) -> np.ndarray:
    """FSI-style 3-class canopy density from NDVI (0=non,1=open,2=moderate,3=dense)."""
    n = np.asarray(ndvi, float)
    d = (n > t_open).astype(np.int16) + (n > t_mod).astype(np.int16) + (n > t_dense).astype(np.int16)
    return d.astype(np.float32)

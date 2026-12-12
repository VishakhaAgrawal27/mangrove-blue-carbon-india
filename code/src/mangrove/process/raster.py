"""Local raster I/O: read GeoTIFF stacks (rasterio), align years into (T,C,H,W), write maps.

Pulls a file from Drive automatically if it's missing locally (resume-from-Drive contract).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..errors import ValidationError
from ..logging_utils import get_logger

log = get_logger("raster")


def read_geotiff(path: str | Path):
    """Return (array[C,H,W], profile). Raises ValidationError on unreadable/empty file."""
    import rasterio
    path = Path(path)
    if not path.exists():
        raise ValidationError(f"raster not found: {path}",
                              hint="pull it from Drive (Drive.pull) before reading")
    try:
        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)
            prof = src.profile
            nod = src.nodata
        if nod is not None:
            arr = np.where(arr == nod, np.nan, arr)
        if arr.size == 0:
            raise ValidationError(f"empty raster: {path}")
        return arr, prof
    except Exception as e:  # noqa: BLE001
        raise ValidationError(f"failed to read {path}: {e}") from e


def ensure_local(drive, remote_rel: str, local: str | Path) -> Path:
    """Pull `remote_rel` from Drive into `local` if absent. Disk-guarded: before fetching, the remote
    size is read (best-effort) and `require_free` refuses the pull if free space on the target
    filesystem is below size x 1.3 — failing fast with a clear DiskSpaceError instead of a partial
    write + opaque ENOSPC on the node-local, shared /scratch."""
    local = Path(local)
    if local.exists():
        return local
    # Earth Engine auto-tiles large-AOI exports into <stem>-NNNN-NNNN.tif shards. Probe for shards FIRST
    # via ONE fast folder listing (~5 s): a not-found single-file pull is SLOW because rclone must list
    # the whole Drive folder to conclude absence (~40 s-to-minutes observed). Files that are NOT sharded
    # (the common case) find no shards here and fall through to the normal single-file pull below.
    merged = reassemble_from_tiles(drive, remote_rel, local)
    if merged is not None:
        return merged                        # shards present -> reassembled (not re-uploaded; re-derivable)
    need = None
    try:
        need = drive.size(remote_rel)        # None / AttributeError (e.g. test stubs) -> skip guard
    except Exception:  # noqa: BLE001
        need = None
    if need:
        from ..diskutil import require_free
        require_free(local.parent, need)
    log.info("pulling %s from Drive", remote_rel)
    return drive.pull(remote_rel, local)


def reassemble_from_tiles(drive, remote_rel: str, local: str | Path):
    """If `remote_rel` is absent on Drive but GEE export shards `<stem>-NNNN-NNNN.tif` exist, pull all
    shards and mosaic them (rasterio.merge) into `local`. Returns the local Path, or None if no shards.
    GEE auto-tiles exports whose AOI exceeds a single tile (here: the large Sundarbans/Kachchh stacks)."""
    import re
    import shutil
    import tempfile
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.transform import from_origin

    p = Path(remote_rel)
    parent = "" if str(p.parent) in (".", "") else str(p.parent)
    pat = re.compile(re.escape(p.stem) + r"-\d{10}-\d{10}\.tif$")
    try:
        shards = sorted(f for f in drive.list(parent) if pat.search(f))
    except Exception:  # noqa: BLE001
        return None
    if not shards:
        return None
    local = Path(local); local.parent.mkdir(parents=True, exist_ok=True)
    # temp shards on the SAME (large) scratch fs as the target, not node-local /tmp which may be tiny
    tmp = Path(tempfile.mkdtemp(prefix="gee_mosaic_", dir=str(local.parent)))
    srcs = []
    try:
        # Download shards in PARALLEL (Drive throttles per-connection, not aggregate) — the serial pull
        # at ~1-5 MB/s/shard was the dominant cost on the big sites. Each drive.pull is its own rclone
        # subprocess, so this is process-safe.
        from concurrent.futures import ThreadPoolExecutor
        def _pull(s):
            drive.pull(f"{parent}/{s}" if parent else s, tmp / s)
            return s
        with ThreadPoolExecutor(max_workers=min(4, len(shards))) as ex:   # 4 (not 8): fewer Drive 403s
            for _ in ex.map(_pull, shards):
                pass
        srcs = [rasterio.open(tmp / s) for s in shards]
        # LOW-MEMORY mosaic: GEE shards are non-overlapping spatial tiles on a common grid, so compute
        # the union frame and write each shard into its window ONE AT A TIME (peak ~ one shard, not the
        # full ~20 GB array that rasterio.merge would hold in RAM). Keeps the node footprint small.
        res_x = abs(srcs[0].transform.a); res_y = abs(srcs[0].transform.e)
        left = min(s.bounds.left for s in srcs); right = max(s.bounds.right for s in srcs)
        top = max(s.bounds.top for s in srcs); bottom = min(s.bounds.bottom for s in srcs)
        width = round((right - left) / res_x); height = round((top - bottom) / res_y)
        out_transform = from_origin(left, top, res_x, res_y)
        meta = srcs[0].meta.copy()
        meta.update(height=height, width=width, transform=out_transform,
                    tiled=True, blockxsize=256, blockysize=256, compress="lzw", BIGTIFF="YES")
        with rasterio.open(local, "w", **meta) as dst:
            for s in srcs:
                win = from_bounds(s.bounds.left, s.bounds.bottom, s.bounds.right, s.bounds.top,
                                  out_transform)
                from rasterio.windows import Window
                w = Window(round(win.col_off), round(win.row_off), s.width, s.height)
                dst.write(s.read(), window=w)          # one shard in memory at a time
                s.close()
        srcs = []
        log.info("reassembled %s from %d GEE shards -> %s (%dx%d, windowed)",
                 remote_rel, len(shards), local, height, width)
        return local
    except Exception as e:  # noqa: BLE001
        log.warning("tile reassembly failed for %s: %s", remote_rel, e)
        return None
    finally:
        for s in srcs:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass
        shutil.rmtree(tmp, ignore_errors=True)


def stack_years(paths_by_year: dict[int, str | Path], bands: int | None = None) -> np.ndarray:
    """Read per-year rasters into (T, C, H, W). All must share shape; raises otherwise."""
    years = sorted(paths_by_year)
    arrs = []
    ref_shape = None
    for y in years:
        arr, _ = read_geotiff(paths_by_year[y])
        if bands is not None:
            arr = arr[:bands]
        if ref_shape is None:
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            raise ValidationError(
                f"year {y} raster shape {arr.shape} != reference {ref_shape}",
                hint="re-export with identical region/scale/crs so all years align")
        arrs.append(arr)
    return np.stack(arrs, axis=0)


def grid_lonlat(profile: dict):
    """Return (lon2d, lat2d) pixel-center coordinates for a raster profile (assumes EPSG:4326)."""
    t = profile["transform"]; h = profile["height"]; w = profile["width"]
    cols = np.arange(w) + 0.5; rows = np.arange(h) + 0.5
    lon = t.c + t.a * cols                       # x = c + a*col (+ b*row, ~0 for north-up)
    lat = t.f + t.e * rows                        # y = f + e*row
    return np.meshgrid(lon, lat)


def per_pixel_theil_sen(stack_THW: np.ndarray, years: np.ndarray, chunk_rows: int = 128):
    """Per-pixel Theil-Sen slope + Mann-Kendall significance (PLAN.md §4.3), chunked for memory.

    Returns (slope[H,W], p_value[H,W]). Slope = median of pairwise slopes; MK uses the same
    pair signs with the normal approximation. Memory-bounded by processing `chunk_rows` rows
    at a time (pairs array is (n_pairs, chunk_rows, W))."""
    from scipy.stats import norm
    s = np.asarray(stack_THW, float)
    x = np.asarray(years, float)
    T, H, W = s.shape
    i_idx, j_idx = np.triu_indices(T, k=1)
    dt = (x[j_idx] - x[i_idx])                      # (P,)
    nz = dt != 0
    i_idx, j_idx, dt = i_idx[nz], j_idx[nz], dt[nz]
    P = len(dt)
    slope = np.full((H, W), np.nan, np.float32)
    pval = np.full((H, W), np.nan, np.float32)
    for r0 in range(0, H, chunk_rows):
        r1 = min(r0 + chunk_rows, H)
        sub = s[:, r0:r1, :]                         # (T, rows, W)
        diff = sub[j_idx] - sub[i_idx]              # (P, rows, W)
        with np.errstate(invalid="ignore"):
            sl = diff / dt[:, None, None]
            slope[r0:r1] = np.nanmedian(sl, axis=0).astype(np.float32)
            S = np.nansum(np.sign(diff), axis=0)    # MK S statistic
        n_eff = np.sum(np.isfinite(sub), axis=0)    # valid timesteps per pixel
        var = n_eff * (n_eff - 1) * (2 * n_eff + 5) / 18.0
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(S > 0, (S - 1) / np.sqrt(var),
                         np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
            pval[r0:r1] = (2 * (1 - norm.cdf(np.abs(z)))).astype(np.float32)
    return slope, pval


def per_pixel_ols_slope(stack_THW: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Vectorized per-pixel OLS slope (kept as a fast cross-check of the Theil-Sen trend)."""
    s = np.asarray(stack_THW, float)
    x = np.asarray(years, float)
    xm = x - x.mean()
    denom = np.sum(xm ** 2)
    if denom == 0:
        return np.full(s.shape[1:], np.nan)
    ym = s - np.nanmean(s, axis=0, keepdims=True)
    return (np.nansum(xm[:, None, None] * ym, axis=0) / denom)


def resample_to_grid(src_path: str | Path, target_profile: dict) -> np.ndarray:
    """Reproject/resample a source raster onto the grid defined by target_profile.
    Returns (C,H,W) on the target grid. Used to put global SOC onto each site's grid."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    th, tw = target_profile["height"], target_profile["width"]
    with rasterio.open(src_path) as src:
        n = src.count
        dst = np.full((n, th, tw), np.nan, dtype=np.float32)
        for b in range(n):
            reproject(
                source=rasterio.band(src, b + 1), destination=dst[b],
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=target_profile["transform"], dst_crs=target_profile["crs"],
                resampling=Resampling.bilinear)
    return dst


def write_geotiff(path: str | Path, array: np.ndarray, profile: dict):
    """Write (C,H,W) array as GeoTIFF (LZW), ATOMICALLY: write a sibling temp file, re-open to
    validate it is readable with the expected shape, then os.replace() onto the final path. A crash
    mid-write therefore never leaves a corrupt/truncated .tif at the real path. Creates parent dirs."""
    import rasterio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        array = array[None]
    prof = dict(profile)
    prof.update(count=array.shape[0], dtype="float32", compress="lzw")
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(array.astype(np.float32))
        with rasterio.open(tmp) as chk:                      # validate before committing
            if (chk.count, chk.height, chk.width) != (array.shape[0], array.shape[1], array.shape[2]):
                raise ValidationError(
                    f"atomic write validation failed for {path}: "
                    f"got {(chk.count, chk.height, chk.width)} vs {array.shape}")
        os.replace(tmp, path)                                # atomic within the same directory
    finally:
        if tmp.exists():
            tmp.unlink()
    log.info("wrote %s %s", path, array.shape)
    return path

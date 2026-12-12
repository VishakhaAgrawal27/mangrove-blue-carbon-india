"""Module 3 runner — spatially-explicit Mangrove Vulnerability Index (PLAN.md §4.3), per site.

Builds the 5 component rasters on the site grid (reference = the latest extent raster):
  1 climate exposure (site anomaly, broadcast)   2 SLR exposure (FABDEM + rel-SLR threshold)
  3 cyclone exposure (IBTrACS wind-weighted KDE)  4 anthropogenic (VIIRS NTL change)
  5 ecosystem sensitivity (inverted NDVI trend, Landsat)
normalizes each to [0,1], computes entropy weights, writes component + MVI GeoTIFFs.
Missing inputs drop that component and weights renormalize. Idempotent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger, log_call
from ..process.raster import (ensure_local, read_geotiff, write_geotiff, grid_lonlat,
                              per_pixel_theil_sen, stack_years)
from ..process.climate_assemble import (historical_anomalies, future_climate,
                                        ensure_climate_inputs)
from ..model import vulnerability as V
from .. import artifacts as A

log = get_logger("run.m3")


def _ref_grid(cfg, drive, site_key):
    yr = cfg.raw["time"]["s2_end"]
    local = A.local("extent", cfg, site=site_key, year=yr)
    ensure_local(drive, A.remote_rel("extent", site=site_key, year=yr), local)
    arr, prof = read_geotiff(local)
    return arr[0], prof


def _compute_components(cfg, manifest, drive, site_key):
    """Build the raw (un-normalized) MVI component rasters for one site via the VULN_COMPONENTS
    registry. Returns (comps: {name -> (H,W)}, prof, H, W)."""
    site = cfg.site(site_key)
    data = cfg.path("data")
    ref, prof = _ref_grid(cfg, drive, site_key)
    H, W = ref.shape
    ensure_climate_inputs(cfg, drive, site_key)   # pull GEE climate CSVs before reading them
    from types import SimpleNamespace
    from ..registry import VULN_COMPONENTS, load_plugins
    load_plugins()
    vctx = SimpleNamespace(cfg=cfg, manifest=manifest, drive=drive, site=site,
                           site_key=site_key, prof=prof, H=H, W=W, data=data)
    comps: dict[str, np.ndarray] = {}
    for name in cfg.vuln_components:
        try:
            arr = VULN_COMPONENTS[name](vctx)
        except Exception as e:  # noqa: BLE001
            log.warning("vuln component '%s' errored: %s", name, e)
            arr = None
        if arr is not None:
            comps[name] = arr
    return comps, prof, H, W


@log_call("module3")
def run_all(cfg, manifest, drive, sites):
    """CROSS-SITE MVI: normalize each component AND compute entropy weights over the POOLED pixels of
    ALL sites, so the weighting is consistent across sites (valid cross-site priority ranking) and a
    spatially-uniform-within-a-site driver (e.g. climate, which varies BETWEEN sites) carries real
    weight instead of the ~0 it gets under per-site entropy. Two passes: (1) compute + stage each
    site's raw components and accumulate global per-component min/max + a pixel sample; derive the
    cross-site entropy weights (+ equal/PCA sensitivity) from the pooled, globally-normalized sample;
    (2) re-load each site's raw components, global-normalize, and assemble its MVI with the COMMON
    weights. Idempotent (skips when every site's P6 is already done)."""
    import shutil
    sites = list(sites)
    if sites and all(manifest.is_done(f"P6.mvi.{s}") for s in sites):
        log.info("all P6 MVI already done; skip"); return {}
    out = cfg.path("outputs") / "vulnerability"; out.mkdir(parents=True, exist_ok=True)
    stage = out / "_raw_components"; stage.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # ---- PASS 1: compute + stage raw components; accumulate global min/max + pooled samples ----
    gmin: dict[str, float] = {}; gmax: dict[str, float] = {}; samples: dict[str, list] = {}
    site_info: dict[str, dict] = {}
    for sk in sites:
        comps, prof, H, W = _compute_components(cfg, manifest, drive, sk)
        if len(comps) < 2:
            log.warning("Module3 %s: <2 components (%s); skipping site", sk, list(comps)); continue
        raw_paths = {}
        for n, arr in comps.items():
            p = stage / f"{n}_{sk}.tif"
            write_geotiff(p, arr.astype(np.float32), prof); raw_paths[n] = p
            v = arr[np.isfinite(arr)]
            if v.size:
                gmin[n] = min(gmin.get(n, np.inf), float(v.min()))
                gmax[n] = max(gmax.get(n, -np.inf), float(v.max()))
                samples.setdefault(n, []).append(v if v.size <= 100_000 else rng.choice(v, 100_000, replace=False))
        site_info[sk] = dict(prof=prof, H=H, W=W, raw_paths=raw_paths)
    if not site_info:
        raise RuntimeError("cross-site MVI: no site produced >=2 components")

    # components present at EVERY processed site (consistent set for cross-site weights)
    names = [n for n in cfg.vuln_components if all(n in si["raw_paths"] for si in site_info.values())]
    if len(names) < 2:
        raise RuntimeError(f"cross-site MVI: <2 components common to all sites ({names})")

    def gnorm(a, n):
        d = gmax[n] - gmin[n]
        return (a - gmin[n]) / d if d > 0 else np.zeros_like(a, dtype=float)

    # ---- cross-site weights from the pooled, globally-normalized sample ----
    pooled = np.column_stack([gnorm(np.concatenate(samples[n]), n) for n in names])
    pv = np.all(np.isfinite(pooled), axis=1)
    eq = np.full(len(names), 1.0 / len(names))
    w = V.entropy_weights(pooled[pv]) if pv.any() else eq
    sens = {"entropy": w, "equal": eq}
    if pv.any():
        sens["pca"] = V.pca_weights(pooled[pv])
    weight_sensitivity = {m: dict(zip(names, [float(x) for x in wm])) for m, wm in sens.items()}
    weights = dict(zip(names, [float(x) for x in w]))
    log.info("cross-site MVI weights (entropy, %d sites): %s", len(site_info), weights)

    # ---- PASS 2: assemble each site's MVI with the COMMON weights + global normalization ----
    for sk, si in site_info.items():
        prof, H, W = si["prof"], si["H"], si["W"]
        normed = {}
        for n in names:
            raw, _ = read_geotiff(si["raw_paths"][n]); raw = raw[0] if raw.ndim == 3 else raw
            normed[n] = gnorm(raw.astype(float), n)
            p = write_geotiff(A.local("mvi_component", cfg, site=sk, component=n),
                              normed[n].astype(np.float32), prof)
            drive.push(p, A.remote_rel("mvi_component", site=sk, component=n))
        flat = np.column_stack([normed[n].ravel() for n in names])
        mvi = (flat @ w).reshape(H, W).astype(np.float32)
        mpath = write_geotiff(A.local("mvi", cfg, site=sk), mvi, prof)
        drive.push(mpath, A.remote_rel("mvi", site=sk))
        mvi_mean_by_method = {m: float(np.nanmean((flat @ wm).reshape(H, W)))
                              for m, wm in sens.items() if len(wm) == len(names)}
        manifest.mark_done(f"P6.mvi.{sk}", produced_by="module3",
                           meta={"components": names, "weights": weights,
                                 "mvi_mean": float(np.nanmean(mvi)),
                                 "weighting_primary": "entropy_crosssite",
                                 "weight_sensitivity": weight_sensitivity,
                                 "mvi_mean_by_method": mvi_mean_by_method})
        log.info("Module3 %s done (cross-site). mvi_mean=%.3f", sk, float(np.nanmean(mvi)))
    shutil.rmtree(stage, ignore_errors=True)
    return weights


def run(cfg, manifest, drive, site_key: str):
    """Single-site entry (back-compat). Cross-site weighting needs all sites together, so the pipeline
    calls run_all over the full site list; a lone site degenerates to per-site weighting."""
    return run_all(cfg, manifest, drive, [site_key])


def _relative_slr_threshold(cfg, site_key, data) -> float:
    """Inundation threshold h_max (m) = relative SLR at the far horizon, from REAL data only:
    1) CMIP6 ensemble-median relative SLR (zos+zostoga+VLM) under the high scenario, else
    2) PSMSL tide-gauge linear trend (includes land motion) projected to the horizon.
    Raises if neither is available (caller then skips the SLR component — no fabricated value)."""
    import numpy as np
    target = max(cfg.raw["time"]["projection_years"])
    site = cfg.site(site_key)
    # 1) CMIP6
    vals = []
    for gcm in cfg.raw["gcms"]:
        try:
            fut = future_climate(cfg, site_key, data / "raw", "ssp585", gcm, None)
            if "slr_rel" in getattr(fut, "columns", []) and target in fut.index:
                sv = float(fut.loc[target, "slr_rel"])
                if np.isfinite(sv):     # a single NaN GCM must NOT poison the ensemble median -> h_max=nan
                    vals.append(sv)
        except Exception:  # noqa: BLE001
            continue
    if vals:
        return max(float(np.median(vals)), 0.1)
    # 2) PSMSL trend
    from .module3 import _psmsl_trend  # self-import safe at call time
    tr = _psmsl_trend(cfg, site_key, data)
    if tr is not None:
        return max(tr / 1000.0 * (target - 2020), 0.1)
    raise ValueError("no CMIP6 zos or PSMSL data for SLR threshold")


def _psmsl_trend(cfg, site_key, data):
    """Linear trend (mm/yr) from a PSMSL .rlrdata station near the site, or None."""
    import numpy as np
    from ..download.manual.psmsl import STATIONS
    for sid in STATIONS.get(site_key, []):
        p = data / "raw" / "psmsl" / f"{sid}.rlrdata"
        if not p.exists():
            continue
        try:
            rows = [ln.split(";") for ln in p.read_text().splitlines() if ln.strip()]
            yr = np.array([float(r[0]) for r in rows])
            val = np.array([float(r[1]) for r in rows])
            m = val > -9000
            if m.sum() >= 10:
                A = np.vstack([yr[m], np.ones(m.sum())]).T
                slope = np.linalg.lstsq(A, val[m], rcond=None)[0][0]  # mm/yr
                return float(slope)
        except Exception:  # noqa: BLE001
            continue
    return None


def _resize(a, H, W):
    """Nearest-neighbour resize of a 2-D array to (H,W) without scipy."""
    a = np.asarray(a, float)
    ys = (np.linspace(0, a.shape[0] - 1, H)).astype(int)
    xs = (np.linspace(0, a.shape[1] - 1, W)).astype(int)
    return a[np.ix_(ys, xs)].astype(np.float32)

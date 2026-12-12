"""Module 2 runner — AGB ensemble + total ecosystem carbon (PLAN.md §4.2), per site.

Trains the RF+XGB+FCNN->Ridge ensemble on the model-group's GEDI footprints (Pichavaram
pools with Muthupet), applies it wall-to-wall within each year's mangrove mask, adds BGB
(root:shoot) and SOC (Maxwell, resampled to grid), writes AGB + total-carbon GeoTIFFs,
and runs the field-range validation. Idempotent.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger, log_call
from ..process.gee_csv import load_gee_table
from ..process.raster import ensure_local, read_geotiff, write_geotiff, resample_to_grid
from ..process import inference as INF
from ..registry import AGB_MODELS, load_plugins
from .. import artifacts as A
from ..analysis.carbon import carbon_components, carbon_fraction_sensitivity
from ..errors import MangroveError
from ..analysis.validation import field_consistency

log = get_logger("run.m2")
# Label / index / coordinate columns that are never predictors. (GEDI-only columns like rh98_1/rh100
# are dropped automatically by intersecting with the raster band names below — but the wall-to-wall
# rh98 canopy-height band, which IS in the raster and is the strongest biomass predictor, is kept.)
NON_FEATURE = {"class", "agbd", "agbd_se", "lon", "lat", "system:index"}


def _feature_raster_bands(manifest, cfg, members):
    """Band names of the wall-to-wall S2 feature raster (from the features_s2 export manifest). Used to
    intersect with the GEDI-table columns so the AGB model trains only on inference-available features.
    Returns None if no export band list is recorded (caller then keeps all non-label numeric columns)."""
    for sk in members:
        for y in range(cfg.raw["time"]["s2_start"], cfg.raw["time"]["s2_end"] + 1):
            b = (manifest.get(f"export.features_s2.{sk}.{y}") or {}).get("meta", {}).get("bands")
            if b:
                return list(b)
    return None


def _group_table(cfg, drive, data, group_members):
    """Concatenate GEDI tables for all sites in a model group."""
    import pandas as pd
    frames = []
    for sk in group_members:
        rel = A.remote_rel("gedi", site=sk)
        try:
            p = ensure_local(drive, rel, A.local("gedi", cfg, site=sk))
            frames.append(load_gee_table(p))
        except Exception as e:  # noqa: BLE001
            log.warning("missing GEDI table %s (%s)", rel, e)
    if not frames:
        raise FileNotFoundError(f"no GEDI tables for group {group_members}")
    return pd.concat(frames, ignore_index=True)


@log_call("module2")
def run(cfg, manifest, drive, site_key: str):
    key = f"P5.agb.{site_key}"
    if manifest.is_done(key):
        log.info("skip %s (done)", key)
        return
    site = cfg.site(site_key)
    group = site.model_group
    members = cfg.model_groups()[group]
    data = cfg.path("data"); out = cfg.path("outputs") / "carbon"
    out.mkdir(parents=True, exist_ok=True)

    # 1) train (once per group, reused by pooled sites) — model selected by cfg.role('agb')
    load_plugins()
    amodel = AGB_MODELS[cfg.role("agb")]()
    df = _group_table(cfg, drive, data, members)
    # Train ONLY on features that also exist wall-to-wall in the inference raster (train == inference):
    # intersect the GEDI-table columns with the features_s2 raster band names. This keeps the valuable
    # wall-to-wall rh98 (canopy height) and drops table-only columns (the rh98_1 duplicate, rh100, ...)
    # that would otherwise cause a feature/band mismatch at inference.
    raster_bands = _feature_raster_bands(manifest, cfg, members)
    feats = [c for c in df.columns
             if c not in NON_FEATURE and df[c].dtype != object
             and (raster_bands is None or c in raster_bands)]
    res = amodel.fit(df, feats, label="agbd", model_cfg=cfg.raw["model"],
                     model_path=A.local("agb_model", cfg, group=group))
    log.info("Module2 %s (group %s) AGB CV: %s", site_key, group, res.cv_metrics.get("stack"))

    # 2) SOC global -> per-grid (resampled later to each year's grid)
    soc_files = (manifest.get("download.maxwell_soc") or {}).get("meta", {}).get("files", [])
    soc_global = Path(soc_files[0]) if soc_files else None

    years = list(range(cfg.raw["time"]["s2_start"], cfg.raw["time"]["s2_end"] + 1))
    val = None
    cf_sens: dict = {}
    produced: list[int] = []                 # years that yielded carbon
    skipped: list[dict] = []                 # dropped years + reason (never silent)
    cf_primary = cfg.raw["carbon"]["carbon_fraction"]
    soc_missing = not (soc_global and soc_global.exists())
    if soc_missing:                          # SOC is the majority of mangrove carbon — flag loudly
        log.warning("Module2 %s: SOC product UNAVAILABLE -> total carbon = biomass pools only (SOC=0)",
                    site_key)
    for year in years:
        feat_local = A.local("feat_s2", cfg, site=site_key, year=year)
        ext_local = A.local("extent", cfg, site=site_key, year=year)
        try:
            ensure_local(drive, A.remote_rel("feat_s2", site=site_key, year=year), feat_local)
            ensure_local(drive, A.remote_rel("extent", site=site_key, year=year), ext_local)
        except Exception as e:  # noqa: BLE001
            log.warning("Module2 %s %d: inputs unavailable (%s); skipping year", site_key, year, e)
            skipped.append({"year": year, "reason": f"inputs unavailable: {e}"[:200]})
            continue
        mask, _ = read_geotiff(ext_local)
        if not np.any(mask[0] == 1):     # empty extent (e.g. a cloud-blank year) -> skip, but recorded
            log.warning("Module2 %s %d: extent has no mangrove pixels -> skipping year", site_key, year)
            skipped.append({"year": year, "reason": "empty extent (no mangrove pixels)"})
            continue
        bands = manifest.get(f"export.features_s2.{site_key}.{year}")
        band_names = (bands or {}).get("meta", {}).get("bands") or feats
        idx = [band_names.index(f) for f in feats if f in band_names]
        if len(idx) != len(feats):  # silent feature/band mismatch would corrupt AGB
            missing = [f for f in feats if f not in band_names]
            raise RuntimeError(f"Module2 {site_key} {year}: feature/band mismatch — model "
                               f"expects {len(feats)} feats, raster has {len(idx)}; missing {missing}")

        def _agb_block(block):  # noqa: B023  (used immediately within this iteration)
            a, s = amodel.predict_raster(res, block, feature_index=idx)
            return np.stack([a, s])

        # windowed (block-by-block) AGB inference so the largest sites never OOM on a full stack read
        out, prof = INF.apply_windowed(feat_local, _agb_block, n_out=2)
        agb = INF.apply_mask(out[0], mask[0], 1)
        spread = out[1]

        soc = np.full_like(agb, 0.0)
        if not soc_missing:
            try:
                soc = resample_to_grid(soc_global, prof)[0]
                # SOC nodata (a large negative sentinel) at coastal pixels outside the SOC product would
                # otherwise leak into total carbon (observed ~ -32765). Clip to non-negative + nan->0.
                soc = np.clip(np.nan_to_num(soc, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
            except Exception as e:  # noqa: BLE001
                log.warning("Module2 %s %d: SOC resample failed (%s); using 0 this year", site_key, year, e)
                soc = np.full_like(agb, 0.0)
        # PRIMARY carbon uses the validated global 0.47 (IPCC) carbon fraction — unchanged.
        comp = carbon_components(agb, soc, root_to_shoot=site.root_to_shoot,
                                 carbon_fraction=cf_primary, pools=cfg.carbon_pools)
        apath = write_geotiff(A.local("agb", cfg, site=site_key, year=year),
                              np.stack([agb, spread]), prof)
        cpath = write_geotiff(A.local("carbon_total", cfg, site=site_key, year=year),
                              comp["c_total"], prof)
        drive.push(apath, A.remote_rel("agb", site=site_key, year=year))
        drive.push(cpath, A.remote_rel("carbon_total", site=site_key, year=year))
        produced.append(year)
        # Bound scratch footprint on huge sites (Sundarbans feat_s2 ~10 GB/yr): the carbon + AGB
        # deliverables for this year are now durably pushed (drive.push verifies, raises on failure),
        # and the feature stack is an INPUT that is re-derivable from Drive (single file or GEE shards),
        # so its local copy is safe to reclaim. Drive=truth, scratch=cache. Gated by env (default off).
        if os.environ.get("MANGROVE_EVICT_FEATURES") == "1":
            try:
                Path(feat_local).unlink(missing_ok=True)
                log.info("evicted local %s (carbon durable on Drive; input re-derivable)",
                         Path(feat_local).name)
            except Exception as e:  # noqa: BLE001
                log.warning("feature eviction skipped %s %d: %s", site_key, year, e)
        # field-consistency + CF sensitivity from the LAST SUCCESSFULLY-PRODUCED year (not years[-1],
        # which may have been skipped -> would have left field_check silently None).
        val = field_consistency(site_key, agb)
        cf_band = {0.458, cf_primary, 0.498}
        if site.carbon_fraction is not None:
            cf_band.add(float(site.carbon_fraction))
        cf_sens = carbon_fraction_sensitivity(comp, cf_primary, sorted(cf_band))

    if not produced:                         # produced nothing -> a FAILURE, never a silent "done"
        manifest.mark_failed(key, f"0/{len(years)} carbon years produced; skipped={[s['year'] for s in skipped]}")
        raise MangroveError(f"Module2 {site_key}: produced 0 of {len(years)} carbon years",
                            hint="extent/feature inputs unavailable or all-empty on Drive")
    if skipped:
        log.warning("Module2 %s: produced %d/%d carbon years; SKIPPED %s",
                    site_key, len(produced), len(years), [s["year"] for s in skipped])
    manifest.mark_done(key, produced_by="module2",
                       meta={"agb_cv": res.cv_metrics.get("stack"), "field_check": val,
                             "years_expected": len(years), "years_produced": produced,
                             "years_skipped": skipped, "soc_available": not soc_missing,
                             "group": group, "carbon_fraction_primary": cf_primary,
                             "cf_sensitivity_mean_density": cf_sens})
    log.info("Module2 %s done. field check: %s", site_key, val)
    return res.cv_metrics.get("stack")

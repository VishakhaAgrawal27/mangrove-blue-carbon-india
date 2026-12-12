"""Module 4 runner — ConvLSTM AGB trajectory + climate-scenario projection (PLAN.md §4.4).

Assembles the 8-channel (T,C,H,W) Landsat-era tensor per site, trains the ConvLSTM
(resume-safe), then projects AGB to each horizon under each (GCM, SSP) by swapping the
climate channels (2,3,4) for the bias-corrected future values; reports the GCM-ensemble
median + 10-90th pct and the persistence/linear-trend baselines. Idempotent.

Channels: 0 AGB, 1 NDVI, 2 SST-anom, 3 precip-anom, 4 SLR-exposure, 5 cyclone, 6 NTL, 7 elev.
The AGB channel is built by a real GEDI-trained Landsat-feature AGB ensemble (gedi_ls_<site>.csv),
applied to every Landsat year — one consistent sensor, no cross-sensor transfer. The only
assumption is temporal stationarity of the feature->biomass map pre-2019 (PLAN §4.4 caveat).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..logging_utils import get_logger, log_call
from ..process.raster import (ensure_local, read_geotiff, write_geotiff, stack_years,
                              resample_to_grid, grid_lonlat)
from ..process.climate_assemble import (historical_anomalies, future_climate,
                                        ensure_climate_inputs)
from ..process import tiling
from ..model import baselines
from ..model import vulnerability as V
from ..registry import AGB_MODELS, TEMPORAL_MODELS, load_plugins
from .. import artifacts as A

log = get_logger("run.m4")


def _landsat_band_index(manifest, site_key, year, name):
    e = manifest.get(f"export.features_landsat.{site_key}.{year}")
    bn = (e or {}).get("meta", {}).get("bands", [])
    return bn.index(name) if name in bn else None


def _landsat_agb_model(cfg, manifest, drive, site_key, data):
    """Real GEDI-trained Landsat-feature AGB ensemble (spatial-block CV), per model group.
    Trains on gedi_ls_<members>.csv (Landsat features sampled at GEDI footprints). Returns
    (EnsembleResult, feature_names) or (None, None) if no Landsat GEDI table is available."""
    import pandas as pd
    from ..process.gee_csv import load_gee_table
    load_plugins()
    amodel = AGB_MODELS[cfg.role("agb")]()
    NON = {"agbd", "agbd_se", "lon", "lat", "system:index"}
    group = cfg.site(site_key).model_group
    members = cfg.model_groups()[group]
    frames = []
    for sk in members:
        try:
            p = ensure_local(drive, A.remote_rel("gedi_ls", site=sk),
                             A.local("gedi_ls", cfg, site=sk))
            frames.append(load_gee_table(p))
        except Exception:  # noqa: BLE001
            continue
    if not frames:
        log.warning("no Landsat GEDI table for group %s; AGB channel will be 0", group)
        return None, None
    df = pd.concat(frames, ignore_index=True)
    # Intersect training columns with the wall-to-wall Landsat feature-raster bands (train == inference):
    # keeps any band present in the raster (incl. rh98 if exported), drops table-only columns (rh98_1
    # duplicate, rh100, ...). Band names from the features_landsat export manifest.
    ls_bands = None
    for sk in members:
        for y in range(cfg.raw["time"]["landsat_start"], cfg.raw["time"]["landsat_end"] + 1):
            b = (manifest.get(f"export.features_landsat.{sk}.{y}") or {}).get("meta", {}).get("bands")
            if b:
                ls_bands = list(b); break
        if ls_bands:
            break
    feats = [c for c in df.columns
             if c not in NON and df[c].dtype != object and (ls_bands is None or c in ls_bands)]
    res = amodel.fit(df, feats, label="agbd", model_cfg=cfg.raw["model"],
                     model_path=A.local("agb_ls_model", cfg, group=group))
    log.info("Landsat GEDI AGB ensemble (group %s) CV: %s", group, res.cv_metrics.get("stack"))
    return res, feats


def assemble_tensor(cfg, manifest, drive, site_key):
    """Return (stack (T,C,H,W), years, profile) for the Landsat era. Missing channels -> 0."""
    data = cfg.path("data")
    ensure_climate_inputs(cfg, drive, site_key)   # pull GEE climate CSVs before reading them
    yr_ref = cfg.raw["time"]["s2_end"]
    ref_local = A.local("extent", cfg, site=site_key, year=yr_ref)
    ensure_local(drive, A.remote_rel("extent", site=site_key, year=yr_ref), ref_local)
    ref, prof = read_geotiff(ref_local)
    H, W = ref.shape[1:] if ref.ndim == 3 else ref.shape

    years = list(range(cfg.raw["time"]["landsat_start"], cfg.raw["time"]["landsat_end"] + 1))
    ls_paths = {}
    for y in years:
        lp = A.local("feat_ls", cfg, site=site_key, year=y)
        try:
            ensure_local(drive, A.remote_rel("feat_ls", site=site_key, year=y), lp); ls_paths[y] = lp
        except Exception:  # noqa: BLE001
            continue
    years = sorted(ls_paths)
    if len(years) < 3:
        raise RuntimeError(f"Module4 {site_key}: <3 Landsat years available; run P2 first")

    agb_res, agb_feats = _landsat_agb_model(cfg, manifest, drive, site_key, data)
    agb_model = AGB_MODELS[cfg.role("agb")]()
    anom = historical_anomalies(cfg, site_key, data / "raw")

    # static elevation
    fab = A.local("fabdem", cfg, site=site_key)
    elev = None
    try:
        ensure_local(drive, A.remote_rel("fabdem", site=site_key), fab)
        elev = resample_to_grid(fab, prof)[0]
    except Exception:  # noqa: BLE001
        pass
    # static night-time lights
    ntl = None
    viirs = A.local("viirs", cfg, site=site_key)
    try:
        ensure_local(drive, A.remote_rel("viirs", site=site_key), viirs)
        ntl = np.nan_to_num(resample_to_grid(viirs, prof)[0])
    except Exception:  # noqa: BLE001
        pass

    band_names_ls = (manifest.get(f"export.features_landsat.{site_key}.{years[-1]}") or {}
                     ).get("meta", {}).get("bands", [])
    # Resample each year's Landsat features once (shared by the agb + ndvi channels), then build the
    # ConvLSTM tensor channel-by-channel via the registry. Channel ORDER/COUNT (hence model in_ch) =
    # cfg.temporal_channels. Adding a driver channel = register it (plugins/channels.py) + list it.
    ls_by_year = {y: resample_to_grid(ls_paths[y], prof) for y in years}
    from types import SimpleNamespace
    from ..registry import TEMPORAL_CHANNELS, load_plugins
    load_plugins()
    cctx = SimpleNamespace(years=years, ls_by_year=ls_by_year, band_names_ls=band_names_ls,
                           anom=anom, elev=elev, ntl=ntl, agb_res=agb_res, agb_feats=agb_feats,
                           agb_model=agb_model, prof=prof, H=H, W=W, cfg=cfg, manifest=manifest,
                           site_key=site_key, drive=drive)
    channels = cfg.temporal_channels
    stack = np.zeros((len(years), len(channels), H, W), dtype=np.float32)
    for ci, name in enumerate(channels):
        stack[:, ci] = TEMPORAL_CHANNELS[name]().build(cctx)
    return np.nan_to_num(stack), np.array(years), prof


@log_call("module4")
def run(cfg, manifest, drive, site_key, train=True, project=True):
    key = f"P7.convlstm.{site_key}"
    out = cfg.path("outputs") / "projections"; out.mkdir(parents=True, exist_ok=True)
    final = A.local("convlstm_final", cfg, site=site_key)

    stack, years, prof = assemble_tensor(cfg, manifest, drive, site_key)
    cfg4 = cfg.raw["model"]["convlstm"]
    C = stack.shape[1]                       # in_ch = number of configured temporal channels
    load_plugins()
    tmodel = TEMPORAL_MODELS[cfg.role("temporal")]()
    patches, coords = tiling.build_sequences(stack, mask_channel=0, patch=cfg4["patch"])
    if not patches:
        raise RuntimeError(f"Module4 {site_key}: no valid patches")
    X = np.stack(patches)
    y_agb = X[:, -1, 0:1]; y_mask = (X[:, -1, 0:1] > 0).astype("float32")
    Xin = X[:, :-1]
    n = len(Xin); cut = max(1, int(0.8 * n))
    model = tmodel.build(in_ch=C, model_cfg=cfg4)

    if train and not (manifest.is_done(key) and final.exists()):
        train_ds = tmodel.dataset(Xin[:cut], y_agb[:cut], y_mask[:cut])
        val_ds = tmodel.dataset(Xin[cut:], y_agb[cut:], y_mask[cut:])
        tmodel.train(model, train_ds, val_ds,
                     ckpt_path=A.local("convlstm_ckpt", cfg, site=site_key),
                     model_cfg=cfg4, drive=drive,
                     drive_rel=A.remote_rel("convlstm_ckpt", site=site_key))
        import torch
        torch.save({"model": model.state_dict()}, final)
        drive.push(final, A.remote_rel("convlstm_final", site=site_key))
    elif final.exists():
        import torch
        model.load_state_dict(torch.load(final, map_location="cpu")["model"])

    results = {}
    if project:
        results = _project(cfg, manifest, drive, site_key, tmodel, model, stack, years, prof, out)
    manifest.mark_done(key, path=final if final.exists() else None, produced_by="module4",
                       meta={"projections": list(results)})
    return results


def _project(cfg, manifest, drive, site_key, tmodel, model, stack, years, prof, out):
    """For each (scenario, gcm, horizon) swap climate channels and predict the AGB map."""
    data = cfg.path("data")
    anom = historical_anomalies(cfg, site_key, data / "raw")
    full = stack[None]                      # (1,T,C,H,W) single big tile (or tile internally)
    from ..registry import TEMPORAL_CHANNELS, BASELINES, load_plugins
    load_plugins()
    channels = cfg.temporal_channels
    results = {}
    base_names = cfg.raw.get("baselines", ["linear_trend"])      # report EVERY configured baseline
    baseline_maps = {hz: {b: BASELINES[b](stack[:, 0], years, hz) for b in base_names}
                     for hz in cfg.raw["time"]["projection_years"]}
    for scenario in cfg.raw["scenarios"]:
        for hz in cfg.raw["time"]["projection_years"]:
            maps = []
            for gcm in cfg.raw["gcms"]:
                fut = future_climate(cfg, site_key, data / "raw", scenario, gcm, anom)
                seq = stack.copy()
                if not fut.empty and hz in getattr(fut, "index", []):
                    row = fut.loc[hz]
                    # each channel swaps itself for the projection (registry-driven, was hardcoded 2/3/4)
                    for ci, name in enumerate(channels):
                        TEMPORAL_CHANNELS[name]().apply_future(seq, ci, fut, row)
                # predict on tiles
                pred = _predict_full(tmodel, model, seq, cfg.raw["model"]["convlstm"]["patch"])
                maps.append(pred)
            arr = np.stack(maps)
            median = np.nanmedian(arr, axis=0)
            p10, p90 = np.nanpercentile(arr, [10, 90], axis=0)
            tag = f"{site_key}_{scenario}_{hz}"
            mpath = write_geotiff(A.local("projection", cfg, site=site_key, scenario=scenario,
                                          horizon=hz), np.stack([median, p10, p90]), prof)
            drive.push(mpath, A.remote_rel("projection", site=site_key, scenario=scenario, horizon=hz))
            res = dict(mean=float(np.nanmean(median)))
            for b in base_names:
                res[f"{b}_baseline"] = float(np.nanmean(baseline_maps[hz][b]))
            results[tag] = res
            log.info("projected %s: mean AGB=%.1f | baselines %s", tag, res["mean"],
                     {b: round(res[f"{b}_baseline"], 1) for b in base_names})
    return results


def _predict_full(tmodel, model, seq, patch):
    """Tile a full (T,C,H,W) seq, predict each patch's next-step AGB, reassemble."""
    T, C, H, W = seq.shape
    patches, coords = tiling.build_sequences(seq, mask_channel=0, patch=patch, min_valid_frac=0.0)
    if not patches:
        return np.full((H, W), np.nan, np.float32)
    preds = []
    for p in patches:
        pa, _ = tmodel.predict(model, p[None, :-1])
        preds.append(pa[0])                # (1,patch,patch)
    return tiling.reassemble(preds, coords, T, 1, H, W, patch)[0]

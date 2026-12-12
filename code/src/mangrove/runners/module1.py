"""Module 1 runner — annual mangrove extent + canopy density (PLAN.md §4.1), per site.

Pulls the labels table + per-year S2/S1 feature stacks from Drive, trains the RF (local,
with spatial-block CV metrics), classifies every year wall-to-wall, writes binary masks +
3-class density GeoTIFFs, and syncs to Drive. Idempotent via the manifest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger, log_call
from ..process.gee_csv import load_gee_table
from ..process.raster import ensure_local, write_geotiff
from ..process import inference as INF
from ..registry import EXTENT_MODELS, load_plugins
from ..errors import MangroveError
from .. import artifacts as A

log = get_logger("run.m1")
NON_FEATURE = {"class", "agbd", "agbd_se", "rh100", "lon", "lat", "system:index"}


def _feature_names_from_bands(manifest, site_key, year) -> list[str] | None:
    e = manifest.get(f"export.features_s2.{site_key}.{year}")
    if e and e.get("meta", {}).get("bands"):
        return [b for b in e["meta"]["bands"] if b not in NON_FEATURE]
    return None


def _feature_names_from_table(df) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE]


@log_call("module1")
def run(cfg, manifest, drive, site_key: str):
    key = f"P4.extent.{site_key}"
    if manifest.is_done(key):
        log.info("skip %s (done)", key)
        return
    data = cfg.path("data"); out = cfg.path("outputs") / "extent"
    out.mkdir(parents=True, exist_ok=True)

    # 1) labels
    lbl_csv = ensure_local(drive, A.remote_rel("labels", site=site_key),
                           A.local("labels", cfg, site=site_key))
    df = load_gee_table(lbl_csv)
    if "class" not in df:
        raise ValueError(f"labels for {site_key} missing 'class' column")
    feats = _feature_names_from_table(df)

    # 2) train + spatial CV  (model selected by cfg.role('extent'))
    load_plugins()
    emodel = EXTENT_MODELS[cfg.role("extent")]()
    mc = cfg.raw["model"]
    cvm = emodel.cv_metrics(df, feats, model_cfg=mc)
    log.info("Module1 %s spatial-CV: %s", site_key, cvm)
    bundle = emodel.fit(df, feats, model_cfg=mc,
                        model_path=A.local("extent_model", cfg, site=site_key))

    # 3) wall-to-wall per year
    years = list(range(cfg.raw["time"]["s2_start"], cfg.raw["time"]["s2_end"] + 1))
    written: list[str] = []
    skipped: list[dict] = []                 # record dropped years so a partial result is never silent
    for year in years:
        rel = A.remote_rel("feat_s2", site=site_key, year=year)
        local = A.local("feat_s2", cfg, site=site_key, year=year)
        try:
            ensure_local(drive, rel, local)
        except Exception as e:  # noqa: BLE001
            log.warning("Module1 %s %d: feature stack unavailable (%s); skipping year", site_key, year, e)
            skipped.append({"year": year, "reason": f"feature stack unavailable: {e}"[:200]})
            continue
        bands = manifest.get(f"export.features_s2.{site_key}.{year}")
        band_names = (bands or {}).get("meta", {}).get("bands") or feats
        idx = [band_names.index(f) for f in feats if f in band_names]
        if len(idx) != len(feats):  # silent feature/band mismatch would corrupt the class map
            missing = [f for f in feats if f not in band_names]
            raise RuntimeError(f"Module1 {site_key} {year}: feature/band mismatch — model "
                               f"expects {len(feats)} feats, raster has {len(idx)}; missing {missing}")
        ndvi_bi = band_names.index("NDVI") if "NDVI" in band_names else None

        def _extent_block(block):  # noqa: B023  (used immediately within this iteration)
            m = emodel.classify(bundle, block, feature_index=idx)
            d = (INF.apply_mask(INF.density_from_ndvi(block[ndvi_bi]), m, 1)
                 if ndvi_bi is not None else np.full_like(m, np.nan))
            return np.stack([m, d])

        # windowed (block-by-block) so the largest sites' ~20 GB stacks never OOM on a full read
        out, prof = INF.apply_windowed(local, _extent_block, n_out=2)
        mask, density = out[0], out[1]
        mpath = write_geotiff(A.local("extent", cfg, site=site_key, year=year), mask, prof)
        dpath = write_geotiff(A.local("density", cfg, site=site_key, year=year), density, prof)
        drive.push(mpath, A.remote_rel("extent", site=site_key, year=year))
        drive.push(dpath, A.remote_rel("density", site=site_key, year=year))
        written += [str(mpath), str(dpath)]

    if not written:                          # produced nothing -> a FAILURE, never a silent "done"
        manifest.mark_failed(key, f"0/{len(years)} extent years produced; skipped={[s['year'] for s in skipped]}")
        raise MangroveError(f"Module1 {site_key}: produced 0 of {len(years)} years",
                            hint="feature stacks unavailable on Drive for all years")
    manifest.mark_done(key, produced_by="module1",
                       meta={"cv": cvm, "importance": bundle.get("importance"),
                             "n_year_maps": len(written) // 2,
                             "years_expected": len(years), "years_skipped": skipped})
    if skipped:
        log.warning("Module1 %s: produced %d/%d years; SKIPPED %s",
                    site_key, len(written) // 2, len(years), [s["year"] for s in skipped])
    log.info("Module1 %s done: %d year-maps", site_key, len(written) // 2)
    return cvm

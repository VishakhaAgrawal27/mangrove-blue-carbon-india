"""P8 synthesis — carbon stocks, carbon-at-risk, conservation priority, figures, report.

Combines Module-2 current total-carbon maps, Module-4 projected AGB maps, and Module-3 MVI
into the headline deliverables: carbon-at-risk tables (per site x scenario x horizon),
scenario summaries, priority ranking, and publication figures. Idempotent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger, log_call
from ..process.raster import ensure_local, read_geotiff
from .. import artifacts as A
from ..analysis.carbon import stock_megagrams
from ..analysis.carbon_at_risk import build_risk_table, scenario_summary
from ..viz.figures import save_map, carbon_at_risk_bar

log = get_logger("run.synth")


def _pixel_area_m2(prof):
    a = abs(prof["transform"].a); e = abs(prof["transform"].e)
    # degrees -> m at equator approx; good enough for relative ranking, exact for projected CRS
    return (a * 111320.0) * (e * 110574.0) if prof.get("crs") and prof["crs"].is_geographic else a * e


@log_call("synthesis")
def run(cfg, manifest, drive, sites: list[str]):
    key = "P8.synthesis"
    out = cfg.path("outputs"); fig = cfg.path("figures")
    out.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)
    yr = cfg.raw["time"]["s2_end"]
    cf = cfg.raw["carbon"]["carbon_fraction"]
    records = []

    for sk in sites:
        site = cfg.site(sk)
        # current total carbon
        c_rel = A.remote_rel("carbon_total", site=sk, year=yr)
        c_local = A.local("carbon_total", cfg, site=sk, year=yr)
        mvi_rel = A.remote_rel("mvi", site=sk)
        mvi_local = A.local("mvi", cfg, site=sk)
        try:
            ensure_local(drive, c_rel, c_local)
            cur, prof = read_geotiff(c_local)
        except Exception as e:  # noqa: BLE001
            log.warning("no current carbon map for %s (%s); skipping site", sk, e)
            continue
        px = _pixel_area_m2(prof)
        c_current = stock_megagrams(cur[0], px)         # total ecosystem carbon (biomass+SOC)
        bm_factor = cf * (1 + site.root_to_shoot)        # AGB -> biomass carbon (AGB+BGB)
        # current biomass-carbon stock from the current AGB map
        agb_cur_rel = A.remote_rel("agb", site=sk, year=yr)
        agb_cur_local = A.local("agb", cfg, site=sk, year=yr)
        try:
            ensure_local(drive, agb_cur_rel, agb_cur_local)
            agb_cur, ap = read_geotiff(agb_cur_local)
            c_bio_current = bm_factor * stock_megagrams(agb_cur[0], _pixel_area_m2(ap))
        except Exception as e:  # noqa: BLE001
            log.warning("no current AGB map for %s (%s); skipping site (no fabricated value)", sk, e)
            continue
        try:
            ensure_local(drive, mvi_rel, mvi_local)
            mvi_arr, _ = read_geotiff(mvi_local)
            mvi_mean = float(np.nanmean(mvi_arr))
        except Exception as e:  # noqa: BLE001
            log.warning("synthesis %s: MVI unavailable (%s); recording NaN (NOT a fabricated value)", sk, e)
            mvi_mean = np.nan

        for scen in cfg.raw["scenarios"]:
            for hz in cfg.raw["time"]["projection_years"]:
                pr_rel = A.remote_rel("projection", site=sk, scenario=scen, horizon=hz)
                pr_local = A.local("projection", cfg, site=sk, scenario=scen, horizon=hz)
                try:
                    ensure_local(drive, pr_rel, pr_local)
                    proj, pp = read_geotiff(pr_local)
                except Exception:  # noqa: BLE001
                    continue
                # SOC held constant -> ΔC is biomass-only; c_projected = c_current - ΔC_biomass
                c_bio_proj = bm_factor * stock_megagrams(proj[0], _pixel_area_m2(pp))
                c_projected = c_current - (c_bio_current - c_bio_proj)
                records.append(dict(site=sk, scenario=scen, year=hz,
                                    c_current=c_current, c_projected=c_projected,
                                    mvi=mvi_mean))   # NaN if no MVI map — never a fabricated 0.5

    # Additive provenance artifact: where the 5-GCM subset sits in the CMIP6 ECS/TCR distribution
    # (answers the top reviewer concern re: GCM selection). Never alters projections; fully guarded.
    try:
        from ..analysis.gcm_provenance import positioning_table, positioning_summary
        from ..viz.figures import gcm_sensitivity_figure
        import json
        gdf = positioning_table(cfg.raw.get("gcms"))
        gsum = positioning_summary(cfg.raw.get("gcms"))
        gprov = A.local("gcm_provenance", cfg); gsumf = A.local("gcm_summary", cfg)
        gprov.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_csv(gprov, index=False)
        gsumf.write_text(json.dumps(gsum, indent=2))
        drive.push(gprov, A.remote_rel("gcm_provenance", cfg=cfg))
        drive.push(gsumf, A.remote_rel("gcm_summary", cfg=cfg))
        gf = gcm_sensitivity_figure(gdf, fig / "gcm_ecs_tcr.png", gsum)
        drive.push(gf, f"figures/{gf.name}")
        log.info("GCM provenance: subset mean ECS %s K, covers %s of CMIP6 ECS span, brackets AR6 best=%s",
                 gsum.get("subset_ecs_mean"), gsum.get("ecs_span_covered_frac"), gsum.get("brackets_ar6_best"))
    except Exception as e:  # noqa: BLE001
        log.warning("GCM provenance artifact failed (non-fatal): %s", e)

    if not records:
        log.warning("synthesis: no records assembled (run P5/P6/P7 first)")
        manifest.mark_failed(key, "no inputs")
        return None
    risk = build_risk_table(records)
    car = A.local("carbon_at_risk", cfg); ssum = A.local("scenario_summary", cfg)
    car.parent.mkdir(parents=True, exist_ok=True)
    risk.to_csv(car, index=False)
    summ = scenario_summary(risk); summ.to_csv(ssum, index=False)
    drive.push(car, A.remote_rel("carbon_at_risk", cfg=cfg))
    drive.push(ssum, A.remote_rel("scenario_summary", cfg=cfg))

    for scen in cfg.raw["scenarios"]:
        hz = cfg.raw["time"]["projection_years"][-1]
        try:
            f = carbon_at_risk_bar(risk, fig / f"car_{scen}_{hz}.png", scen, hz)
            drive.push(f, f"figures/{f.name}")
        except Exception as e:  # noqa: BLE001
            log.warning("figure failed %s: %s", scen, e)

    manifest.mark_done(key, path=car, produced_by="synthesis",
                       meta={"n_records": len(records),
                             "scenarios": cfg.raw["scenarios"]})
    log.info("synthesis done: %d records, tables+figures written", len(records))
    return risk

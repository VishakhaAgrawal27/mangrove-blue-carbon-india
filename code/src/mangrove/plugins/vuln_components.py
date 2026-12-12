"""MVI vulnerability components (P6), registered by name.

Each component is ``fn(v) -> ndarray | None`` where ``v`` is a namespace carrying the per-site context
(cfg, manifest, drive, site, site_key, prof, H, W, data). Returning None means "unavailable" — module3
drops it and the entropy weights renormalize over the rest. The runner iterates ``cfg.vuln_components``,
so **adding a vulnerability layer from a new data source = register it here + list it in config**, with
no edit to module3. The five defaults below are faithful extractions of the original inline logic.
"""
from __future__ import annotations

import numpy as np

from ..logging_utils import get_logger
from ..registry import VULN_COMPONENTS

log = get_logger("vuln")


@VULN_COMPONENTS.register("climate")
def _climate(v):
    """Recent (5-yr) mean of summed SST/temp/precip anomalies, broadcast over the grid."""
    from ..process.climate_assemble import historical_anomalies
    try:
        anom = historical_anomalies(v.cfg, v.site_key, v.data / "raw")
        if not anom.empty:
            recent = anom.tail(5).mean(numeric_only=True)
            val = float(np.nansum([recent.get(c, 0.0) for c in
                                   ("sst_anom", "temp_anom", "precip_anom")]))
            return np.full((v.H, v.W), val, dtype=np.float32)
    except Exception as e:  # noqa: BLE001
        log.warning("climate component skipped: %s", e)
    return None


@VULN_COMPONENTS.register("slr")
def _slr(v):
    """SLR exposure from FABDEM elevation + the relative-SLR threshold (CMIP6/PSMSL)."""
    from ..process.raster import ensure_local, resample_to_grid
    from ..model import vulnerability as V
    from ..runners.module3 import _relative_slr_threshold
    from .. import artifacts as A
    fab = A.local("fabdem", v.cfg, site=v.site_key)
    try:
        ensure_local(v.drive, A.remote_rel("fabdem", site=v.site_key), fab)
        elev_g = resample_to_grid(fab, v.prof)[0]
        h_max = _relative_slr_threshold(v.cfg, v.site_key, v.data)
        log.info("Module3 %s SLR threshold h_max=%.3f m", v.site_key, h_max)
        return V.slr_exposure(elev_g, h_max).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        log.warning("SLR component skipped: %s", e)
    return None


@VULN_COMPONENTS.register("cyclone")
def _cyclone(v):
    """Wind-weighted Gaussian KDE of IBTrACS tracks near the site."""
    import pandas as pd
    from ..process.raster import ensure_local, grid_lonlat
    from ..model import vulnerability as V
    from .. import artifacts as A
    basin = v.cfg.cyclone_basin(v.site.country)
    ib_name = A.basename("ibtracs", basin=basin)
    ib = v.data / "raw" / ib_name
    try:
        ensure_local(v.drive, A.remote_rel("ibtracs", basin=basin), ib) if not ib.exists() else None
    except Exception:  # noqa: BLE001
        pass
    if not ib.exists():
        return None
    try:
        df = pd.read_csv(ib, skiprows=[1], low_memory=False)
        df = df[pd.to_numeric(df["LAT"], errors="coerce").notna()]
        lat = pd.to_numeric(df["LAT"]); lon = pd.to_numeric(df["LON"])
        vmax = pd.to_numeric(df.get("WMO_WIND", df.get("USA_WIND")), errors="coerce").fillna(0)
        cx, cy = 0.5 * (v.site.bbox[0] + v.site.bbox[2]), 0.5 * (v.site.bbox[1] + v.site.bbox[3])
        buf = v.cfg.raw["vulnerability"]["cyclone_buffer_km"] / 111.0
        sel = (lon.between(cx - buf, cx + buf)) & (lat.between(cy - buf, cy + buf))
        track = np.column_stack([lon[sel], lat[sel]])
        lon2d, lat2d = grid_lonlat(v.prof)
        # The KDE has a ~50 km bandwidth -> the cyclone field is basin-scale-smooth, so evaluating it at
        # every 10 m pixel (up to ~160 M for the big sites) was the P6 bottleneck for no scientific gain.
        # Compute on a coarse subgrid (~a few hundred px/side) and bilinear-resample to full resolution.
        step = max(1, min(v.H, v.W) // 400)
        clon = lon2d[::step, ::step]; clat = lat2d[::step, ::step]
        cgrid = np.column_stack([clon.ravel(), clat.ravel()])
        ckde = V.cyclone_kde(cgrid, track, vmax[sel].to_numpy(),
                             v.cfg.raw["vulnerability"]["cyclone_bandwidth_km"]).reshape(clon.shape)
        from ..runners.module3 import _resize
        return _resize(ckde, v.H, v.W).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        log.warning("cyclone component skipped: %s", e)
    return None


@VULN_COMPONENTS.register("anthropogenic")
def _anthropogenic(v):
    """VIIRS night-time-lights radiance (proxy for human pressure / land-use change)."""
    from ..process.raster import ensure_local, resample_to_grid
    from .. import artifacts as A
    viirs = A.local("viirs", v.cfg, site=v.site_key)
    try:
        ensure_local(v.drive, A.remote_rel("viirs", site=v.site_key), viirs)
        return np.nan_to_num(resample_to_grid(viirs, v.prof)[0]).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        log.warning("anthropogenic component skipped: %s", e)
    return None


@VULN_COMPONENTS.register("sensitivity")
def _sensitivity(v):
    """Ecosystem sensitivity = inverted Landsat-NDVI Theil-Sen trend (MK-significant emphasised)."""
    from ..process.raster import ensure_local, per_pixel_theil_sen, stack_years
    from ..runners.module3 import _resize
    from .. import artifacts as A
    try:
        years = list(range(v.cfg.raw["time"]["ndvi_trend_start"], v.cfg.raw["time"]["landsat_end"] + 1))
        paths = {}
        for y in years:
            lp = A.local("feat_ls", v.cfg, site=v.site_key, year=y)
            try:
                ensure_local(v.drive, A.remote_rel("feat_ls", site=v.site_key, year=y), lp)
                paths[y] = lp
            except Exception:  # noqa: BLE001
                continue
        if len(paths) >= 5:
            bands = v.manifest.get(f"export.features_landsat.{v.site_key}.{max(paths)}")
            bn = (bands or {}).get("meta", {}).get("bands", [])
            ndvi_idx = bn.index("NDVI") if "NDVI" in bn else 0
            # Read ONLY the NDVI band per year. stack_years(bands=None) loaded all ~14 feat_ls bands x
            # 26 years before slicing NDVI -> a ~14x memory blow-up that OOM-killed the big sites.
            import rasterio
            ndvi_stack = np.stack([
                rasterio.open(paths[y]).read(ndvi_idx + 1).astype(np.float32)  # rasterio is 1-indexed
                for y in sorted(paths)])
            slope, pval = per_pixel_theil_sen(ndvi_stack, np.array(sorted(paths)))
            sens = -slope
            sens = np.where(np.isfinite(pval) & (pval < 0.05), sens * 1.5, sens)
            return (_resize(sens, v.H, v.W) if sens.shape != (v.H, v.W) else sens).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        log.warning("sensitivity component skipped: %s", e)
    return None

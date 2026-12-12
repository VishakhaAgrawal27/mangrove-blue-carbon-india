"""CMIP6 / NEX-GDDP NetCDF -> per-site annual series (xarray).

Selects the nearest ocean/land grid cell to a site, aggregates to annual means, and for
sea level adds the global thermosteric term (zostoga) to dynamic `zos` (PLAN.md M3 fix).
Tolerant of varying coordinate names across models.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import ValidationError
from ..logging_utils import get_logger

log = get_logger("cmip6")


def _open(nc_path):
    try:
        import xarray as xr
    except ImportError as e:
        raise ValidationError("xarray required to read CMIP6 NetCDF",
                              hint="pip install xarray netCDF4") from e
    try:
        return xr.open_dataset(nc_path, decode_times=True)
    except Exception as e:  # noqa: BLE001
        raise ValidationError(f"cannot open NetCDF {nc_path}: {e}") from e


def _coord(ds, *names):
    for n in names:
        if n in ds.coords or n in ds.variables:
            return n
    return None


NEAREST_VALID_MAX_KM = 150.0


def _nearest_valid(da, latv, lonv, lat, lon_q, var, nc_path):
    """Nearest grid cell with data, using the same squared-degree distance as the plain nearest-cell
    selection. Raises if none lies within NEAREST_VALID_MAX_KM (a far-away cell would not represent
    the site)."""
    sp = [d for d in da.dims if d in (latv.dims + lonv.dims)]
    tdims = [d for d in da.dims if d not in sp]
    head = da.isel({tdims[0]: slice(0, 12)}) if tdims else da
    valid = np.isfinite(head.values).any(axis=0) if tdims else np.isfinite(head.values)
    if latv.ndim == 1:
        LA, LO = np.meshgrid(latv.values, lonv.values, indexing="ij")
    else:
        LA, LO = latv.values, lonv.values
    d2 = np.where(valid, (LA - lat) ** 2 + (LO - lon_q) ** 2, np.inf)
    if not np.isfinite(d2).any():
        raise ValidationError(f"no cell with data for '{var}' in {nc_path}")
    yy, xx = np.unravel_index(int(np.argmin(d2)), d2.shape)
    km = float(np.hypot((LA[yy, xx] - lat) * 110.574,
                        (LO[yy, xx] - lon_q) * 111.320 * np.cos(np.radians(lat))))
    if km > NEAREST_VALID_MAX_KM:
        raise ValidationError(f"nearest cell with '{var}' data is {km:.0f} km from ({lat:.2f}, {lon_q:.2f}) "
                              f"in {nc_path}; refusing to treat it as the site")
    log.warning("nearest '%s' cell to (%.2f, %.2f) has no data in %s; using nearest cell with data "
                "(%.2f, %.2f), %.0f km away", var, lat, lon_q, Path(str(nc_path)).name,
                float(LA[yy, xx]), float(LO[yy, xx]), km)
    if latv.ndim == 1:
        return da.isel({latv.dims[0]: int(yy), lonv.dims[0]: int(xx)})
    return da.isel({latv.dims[-2]: int(yy), latv.dims[-1]: int(xx)})


def site_annual_series(nc_path, var: str, lon: float, lat: float) -> pd.Series:
    """Annual-mean series of `var` at the grid cell nearest (lon,lat). Index = year."""
    ds = _open(nc_path)
    if var not in ds:
        cand = [v for v in ds.data_vars]
        raise ValidationError(f"variable '{var}' not in {nc_path}",
                              hint=f"available: {cand}")
    latn = _coord(ds, "lat", "latitude", "nav_lat", "j")
    lonn = _coord(ds, "lon", "longitude", "nav_lon", "i")
    da = ds[var]
    try:
        if latn and lonn:
            latv, lonv = ds[latn], ds[lonn]
            lon_q = lon % 360 if float(lonv.max()) > 180 else lon
            if latv.ndim == 1 and lonv.ndim == 1:
                sel = da.sel({latn: lat, lonn: lon_q}, method="nearest")    # rectilinear grid
            else:
                # curvilinear ocean grid: lat/lon are 2-D (y,x) -> nearest cell by squared distance
                dist = (latv - lat) ** 2 + (lonv - lon_q) ** 2
                yy, xx = np.unravel_index(int(dist.values.argmin()), dist.shape)
                ydim, xdim = latv.dims[-2], latv.dims[-1]
                sel = da.isel({ydim: int(yy), xdim: int(xx)})
            if not np.isfinite(sel.values).any():
                # The nearest cell carries no data: land for an ocean variable such as zos (four of the
                # five GCMs at the Sundarbans), so the whole GCM used to drop out as all-NaN. Take the
                # nearest cell that has data, by the same distance, and say so. Where the nearest cell
                # has data (as before) nothing changes.
                sel = _nearest_valid(da, latv, lonv, lat, lon_q, var, nc_path)
            da = sel
        else:
            dims = [d for d in da.dims if d not in ("time",)]    # global-mean var (e.g. zostoga)
            if dims:
                da = da.mean(dim=dims)
    except ValidationError:
        raise                      # a refused nearest-valid cell must not become a silent spatial mean
    except Exception as e:  # noqa: BLE001
        log.warning("nearest-cell select failed (%s); using spatial mean", e)
        dims = [d for d in da.dims if d not in ("time",)]
        da = da.mean(dim=dims) if dims else da
    tname = _coord(ds, "time", "t")
    s = da.to_series()
    if tname and hasattr(s.index, "year"):
        annual = s.groupby(s.index.year).mean()
    else:
        annual = pd.Series(np.atleast_1d(s.values).ravel())
    annual.index.name = "year"
    return annual.astype(float)


def ensemble_mean_zostoga(zostoga_ncs, lon, lat):
    """Multi-model mean of the GLOBAL thermosteric series (zostoga) across the available GCMs.

    zostoga is a single global-mean quantity per (model, scenario), and global thermosteric
    expansion is relatively model-consistent for a given scenario. So when one GCM lacks zostoga
    (e.g. GFDL-ESM4 here — not published on any ESGF replica), the multi-model mean of the models
    that DO have it is a sound gap-fill — far better than dropping the (large) thermosteric term to
    zero, which would bias that model's relative SLR low. Returns None if none are readable."""
    series = []
    for p in zostoga_ncs:
        try:
            s = site_annual_series(p, "zostoga", lon, lat)
        except Exception:  # noqa: BLE001
            continue
        # Each model's zostoga carries its own large offset (here -5.3 m to +2.6 m). Averaging ABSOLUTE
        # series is only offset-free when every model has every year; a single missing year (EC-Earth3
        # ssp126 lacks 2037, 2070, 2078) then shifts the mean by over a metre in that year. So fill each
        # model's own gaps and express it as the change from its own 2015-2020 mean before averaging.
        s = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1)).interpolate(limit_area="inside")
        base = s.loc[2015:2020]
        if base.notna().any():
            series.append(s - float(base.mean()))
    if not series:
        return None
    return pd.concat(series, axis=1).mean(axis=1)


def relative_sea_level(zos_nc, zostoga, lon, lat, baseline=(2015, 2020)) -> pd.Series:
    """Annual relative sea-level RISE (m) = (dynamic zos + global thermosteric zostoga) expressed as an
    ANOMALY from a present-day baseline. CMIP6 zos/zostoga carry arbitrary model-specific offsets, so
    only the change from a baseline is physically meaningful as 'sea-level rise' (anchoring the series
    to ~0 at present; PSMSL/VLM are added separately in vulnerability). `zostoga` may be a NetCDF path
    OR a pre-computed Series (the ensemble-mean gap-fill for a model missing it)."""
    zos = site_annual_series(zos_nc, "zos", lon, lat)
    try:
        zg = zostoga if isinstance(zostoga, pd.Series) else site_annual_series(zostoga, "zostoga", lon, lat)
        zg = zg.reindex(zos.index).interpolate().fillna(0.0)
    except Exception as e:  # noqa: BLE001
        log.warning("zostoga unavailable (%s); using zos only (dynamic term)", e)
        zg = pd.Series(0.0, index=zos.index)
    total = zos + zg
    b = total[(total.index >= baseline[0]) & (total.index <= baseline[1])]
    return total - (float(b.mean()) if len(b) else float(total.iloc[0]))   # rise from present baseline

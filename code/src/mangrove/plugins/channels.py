"""ConvLSTM input channels (P7), registered by name.

Each channel is an object with:
  * ``build(c) -> ndarray (T,H,W)`` — the channel's full time series, from the shared context ``c``
    (years, ls_by_year resampled, band_names_ls, anom, elev, ntl, agb_res/agb_feats/agb_model, prof,
    H, W, cfg, manifest, site_key).
  * ``apply_future(seq, ci, fut, row)`` — in-place swap of this channel for a projection (no-op for
    static/historical-only channels).

module4 builds the (T, C, H, W) tensor by iterating ``cfg.temporal_channels`` in order, so the channel
ORDER and COUNT (hence the model's ``in_ch``) are config-driven. **Adding a driver channel from a new
data source = register it here + list it in config**, with no edit to module4. The eight defaults below
are a faithful extraction of the original inline assembly (same numerics, same future-swap behaviour).
"""
from __future__ import annotations

import numpy as np

from ..registry import TEMPORAL_CHANNELS


class _Channel:
    future = None
    def apply_future(self, seq, ci, fut, row):  # default: historical/static -> unchanged
        return


@TEMPORAL_CHANNELS.register("agb")
class AGBChannel(_Channel):
    def build(self, c):
        out = np.zeros((len(c.years), c.H, c.W), np.float32)
        if c.agb_res is not None and c.agb_feats:
            idx = [c.band_names_ls.index(f) for f in c.agb_feats if f in c.band_names_ls]
            if idx:
                for ti, y in enumerate(c.years):
                    agb_map, _ = c.agb_model.predict_raster(c.agb_res, c.ls_by_year[y], idx)
                    out[ti] = np.nan_to_num(agb_map)
        return out


@TEMPORAL_CHANNELS.register("ndvi")
class NDVIChannel(_Channel):
    def build(self, c):
        from ..runners.module4 import _landsat_band_index
        out = np.zeros((len(c.years), c.H, c.W), np.float32)
        for ti, y in enumerate(c.years):
            ls = c.ls_by_year[y]
            ndvi_i = _landsat_band_index(c.manifest, c.site_key, y, "NDVI") or 0
            ndvi = ls[ndvi_i] if ndvi_i < ls.shape[0] else np.zeros((c.H, c.W))
            out[ti] = np.nan_to_num(ndvi)
        return out


class _AnomChannel(_Channel):
    anom_key = ""          # which historical anomaly column to read
    future = ""            # which future column swaps it
    def build(self, c):
        out = np.zeros((len(c.years), c.H, c.W), np.float32)
        if not c.anom.empty:
            for ti, y in enumerate(c.years):
                if y in c.anom.index:
                    out[ti] = float(c.anom.loc[y].get(self.anom_key, 0.0) or 0.0)
        return out
    def apply_future(self, seq, ci, fut, row):
        if self.future in fut:
            seq[:, ci] = float(row.get(self.future, seq[-1, ci].mean()))


@TEMPORAL_CHANNELS.register("sst_anom")
class SSTAnomChannel(_AnomChannel):
    anom_key = "sst_anom"
    future = "temp_future"          # historical SST anomaly, swapped by CMIP6 future temperature


@TEMPORAL_CHANNELS.register("precip_anom")
class PrecipAnomChannel(_AnomChannel):
    anom_key = "precip_anom"
    future = "precip_future"


@TEMPORAL_CHANNELS.register("slr")
class SLRChannel(_Channel):
    def build(self, c):
        out = np.zeros((len(c.years), c.H, c.W), np.float32)
        if c.elev is not None:
            from ..model import vulnerability as V
            out[:] = V.slr_exposure(c.elev, 0.5)
        return out
    def apply_future(self, seq, ci, fut, row):
        if "slr_rel" in fut:
            seq[:, ci] = np.clip(seq[:, ci] + float(row.get("slr_rel", 0.0)), 0, 1)


@TEMPORAL_CHANNELS.register("cyclone")
class CycloneChannel(_Channel):
    """Wind-weighted IBTrACS cyclone-exposure KDE on the site grid — a STATIC historical climatology
    (cyclone hazard is not CMIP6-scenario-projected here), so the same exposure map is broadcast across
    all years and left unchanged by apply_future. Identical computation to the Module-3 MVI cyclone
    component (model.vulnerability.cyclone_kde over IBTrACS tracks within the site's cyclone buffer)."""
    def build(self, c):
        out = np.zeros((len(c.years), c.H, c.W), np.float32)
        try:
            import pandas as pd
            from ..model import vulnerability as V
            from ..process.raster import grid_lonlat, ensure_local
            from .. import artifacts as A
            cfg = c.cfg
            site = cfg.site(c.site_key)
            basin = cfg.cyclone_basin(site.country)
            ib = cfg.path("data") / "raw" / A.basename("ibtracs", basin=basin)
            if not ib.exists() and getattr(c, "drive", None) is not None:
                ensure_local(c.drive, A.remote_rel("ibtracs", basin=basin), ib)
            if not ib.exists():
                return out                                       # no IBTrACS -> honest zero
            df = pd.read_csv(ib, skiprows=[1], low_memory=False)
            df = df[pd.to_numeric(df["LAT"], errors="coerce").notna()]
            lon = pd.to_numeric(df["LON"]); lat = pd.to_numeric(df["LAT"])
            vmax = pd.to_numeric(df.get("WMO_WIND", df.get("USA_WIND")), errors="coerce").fillna(0)
            cx, cy = 0.5 * (site.bbox[0] + site.bbox[2]), 0.5 * (site.bbox[1] + site.bbox[3])
            buf = cfg.raw["vulnerability"]["cyclone_buffer_km"] / 111.0
            sel = lon.between(cx - buf, cx + buf) & lat.between(cy - buf, cy + buf)
            track = np.column_stack([lon[sel], lat[sel]])
            lon2d, lat2d = grid_lonlat(c.prof)
            grid = np.column_stack([lon2d.ravel(), lat2d.ravel()])
            kde = V.cyclone_kde(grid, track, vmax[sel].to_numpy(),
                                cfg.raw["vulnerability"]["cyclone_bandwidth_km"])
            out[:] = kde.reshape(c.H, c.W).astype(np.float32)
        except Exception:  # noqa: BLE001 — never break the tensor build; fall back to honest zero
            pass
        return out


@TEMPORAL_CHANNELS.register("ntl")
class NTLChannel(_Channel):
    def build(self, c):
        out = np.zeros((len(c.years), c.H, c.W), np.float32)
        if c.ntl is not None:
            out[:] = c.ntl
        return out


@TEMPORAL_CHANNELS.register("elev")
class ElevChannel(_Channel):
    def build(self, c):
        out = np.zeros((len(c.years), c.H, c.W), np.float32)
        if c.elev is not None:
            out[:] = np.nan_to_num(c.elev)
        return out

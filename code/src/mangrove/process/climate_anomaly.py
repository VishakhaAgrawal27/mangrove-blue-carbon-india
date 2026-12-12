"""Climate baselines, anomalies, and CMIP6 bias correction (quantile mapping).

Pure pandas/numpy — fully unit-testable offline. Consumes the climate CSVs exported by
download.climate_gee and the CMIP6 NetCDF site series, produces anomaly series used by
Module 3 (vulnerability) and Module 4 (ConvLSTM climate channels).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_climatology(df: pd.DataFrame, value_col: str, date_col: str = "date",
                        baseline: tuple[int, int] = (1991, 2020)) -> pd.Series:
    """Per-calendar-month mean over the baseline window. Returns Series indexed 1..12."""
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d[(d[date_col].dt.year >= baseline[0]) & (d[date_col].dt.year <= baseline[1])]
    if d.empty:
        raise ValueError(f"no rows in baseline {baseline} for {value_col}")
    return d.groupby(d[date_col].dt.month)[value_col].mean()


def anomaly_series(df: pd.DataFrame, value_col: str, date_col: str = "date",
                   baseline: tuple[int, int] = (1991, 2020)) -> pd.DataFrame:
    """Append an `<value_col>_anom` column: value minus its month-of-year climatology."""
    clim = monthly_climatology(df, value_col, date_col, baseline)
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out[f"{value_col}_anom"] = out.apply(
        lambda r: r[value_col] - clim.get(r[date_col].month, np.nan), axis=1)
    return out


def annual_anomaly(df: pd.DataFrame, value_col: str, date_col: str = "date",
                   baseline: tuple[int, int] = (1991, 2020)) -> pd.Series:
    """Annual mean anomaly, indexed by year."""
    a = anomaly_series(df, value_col, date_col, baseline)
    a["year"] = a[date_col].dt.year
    return a.groupby("year")[f"{value_col}_anom"].mean()


def quantile_map(model_hist: np.ndarray, model_fut: np.ndarray,
                 obs_hist: np.ndarray, n_q: int = 100) -> np.ndarray:
    """Empirical quantile-mapping bias correction.

    x_corr = F_obs^{-1}( F_modelhist( x_fut ) )
    Maps each future model value through the model-historical CDF, then the observed
    inverse-CDF, removing the model's historical bias. Returns corrected future values.
    """
    model_hist = np.asarray(model_hist, float)
    model_fut = np.asarray(model_fut, float)
    obs_hist = np.asarray(obs_hist, float)
    mh = model_hist[~np.isnan(model_hist)]
    oh = obs_hist[~np.isnan(obs_hist)]
    if mh.size < 2 or oh.size < 2:
        raise ValueError("quantile_map needs >=2 valid points in each historical sample")
    qs = np.linspace(0, 1, n_q)
    mh_q = np.quantile(mh, qs)
    oh_q = np.quantile(oh, qs)
    # CDF of future value under model-hist -> probability -> obs quantile
    p = np.interp(model_fut, mh_q, qs, left=0.0, right=1.0)
    return np.interp(p, qs, oh_q)

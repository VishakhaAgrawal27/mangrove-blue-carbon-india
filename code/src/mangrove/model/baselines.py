"""Forecasting baselines for Module 4 (the honest yardstick for the ConvLSTM).

persistence: last observed value held constant.
linear_trend: per-pixel OLS slope extrapolated.
rf_climate: RandomForest mapping climate drivers -> AGB (no spatial recurrence).
Pure numpy/sklearn — testable.
"""
from __future__ import annotations

import numpy as np


def persistence(series_THW: np.ndarray, horizon_steps: int) -> np.ndarray:
    """series: (T,H,W). Return forecast (H,W) = last timestep, repeated implicitly."""
    return np.asarray(series_THW, float)[-1]


def linear_trend(series_THW: np.ndarray, years: np.ndarray, target_year: float) -> np.ndarray:
    """Per-pixel OLS slope*year + intercept evaluated at target_year."""
    s = np.asarray(series_THW, float)
    years = np.asarray(years, float)
    T, H, W = s.shape
    x = years - years.mean()
    flat = s.reshape(T, -1)
    valid = ~np.isnan(flat)
    out = np.full(flat.shape[1], np.nan)
    for p in range(flat.shape[1]):
        m = valid[:, p]
        if m.sum() >= 2:
            xv, yv = x[m], flat[m, p]
            slope = np.sum((xv - xv.mean()) * (yv - yv.mean())) / np.sum((xv - xv.mean()) ** 2)
            inter = yv.mean() - slope * xv.mean()
            out[p] = slope * (target_year - years.mean()) + inter
    return out.reshape(H, W)


def rf_climate(X_train, y_train, X_pred, n_estimators=300, seed=42):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=seed)
    rf.fit(np.asarray(X_train, float), np.asarray(y_train, float))
    return rf.predict(np.asarray(X_pred, float))


def metrics(y_true, y_pred):
    y, yh = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = ~(np.isnan(y) | np.isnan(yh))
    y, yh = y[m], yh[m]
    if y.size == 0:
        return dict(rmse=np.nan, mae=np.nan, r2=np.nan)
    err = yh - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss = float(np.sum((y - y.mean()) ** 2))
    return dict(rmse=rmse, mae=float(np.mean(np.abs(err))),
                r2=float(1 - np.sum(err ** 2) / ss) if ss > 0 else np.nan)

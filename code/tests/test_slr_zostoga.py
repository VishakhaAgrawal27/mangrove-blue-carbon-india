"""Relative SLR keeps the thermosteric term via an ensemble-mean gap-fill when a GCM lacks zostoga."""
import pandas as pd

from mangrove.process import cmip6


def test_relative_sea_level_is_rise_from_baseline(monkeypatch):
    # zos+zostoga totals: 2015..2020 baseline mean is subtracted so the series is the RISE from present
    # (not the absolute model value). totals = [0.10,0.12,0.14,0.30,0.50] over years below.
    zos = pd.Series([0.05, 0.06, 0.07, 0.20, 0.40], index=[2015, 2018, 2020, 2040, 2050])
    monkeypatch.setattr(cmip6, "site_annual_series", lambda p, v, lo, la: zos.copy())
    zg = pd.Series([0.05, 0.06, 0.07, 0.10, 0.10], index=[2015, 2018, 2020, 2040, 2050])
    sl = cmip6.relative_sea_level("zos.nc", zg, 88.0, 22.0)
    base = (0.10 + 0.12 + 0.14) / 3                       # mean of 2015,2018,2020 totals
    assert round(float(sl.loc[2015]), 3) == round(0.10 - base, 3)   # ~0 near present
    assert round(float(sl.loc[2050]), 3) == round(0.50 - base, 3)   # physical rise to 2050
    assert float(sl.loc[2050]) > float(sl.loc[2015])               # rising


def test_ensemble_mean_zostoga_averages_available_models(monkeypatch):
    # each model is expressed relative to its own 2015-2020 mean before averaging (F-066), so model b's
    # +1.0 m offset must not leak into the ensemble: anomalies are a = 0.1/0.2, b = 0.3/0.4 at 2030/2040
    data = {"a": pd.Series([0.0, 0.0, 0.1, 0.2], index=[2015, 2020, 2030, 2040]),
            "b": pd.Series([1.0, 1.0, 1.3, 1.4], index=[2015, 2020, 2030, 2040])}
    monkeypatch.setattr(cmip6, "site_annual_series", lambda p, v, lo, la: data[str(p)])
    ens = cmip6.ensemble_mean_zostoga(["a", "b"], 0, 0)
    assert [round(float(ens.loc[y]), 3) for y in (2030, 2040)] == [0.2, 0.3]
    assert round(float(ens.loc[2015]), 3) == 0.0


def test_ensemble_mean_zostoga_none_when_unreadable(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no file")
    monkeypatch.setattr(cmip6, "site_annual_series", boom)
    assert cmip6.ensemble_mean_zostoga(["x", "y"], 0, 0) is None
    assert cmip6.ensemble_mean_zostoga([], 0, 0) is None

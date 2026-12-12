"""Projection baselines (the honest yardsticks the ConvLSTM must beat). PLAN.md 4.4.

Each is ``fn(series_THW, years, horizon) -> ndarray`` (a (H,W) map at the horizon). Adding a baseline
= register it + list it in ``baselines:`` config; module4 reports each registered baseline alongside the
model. (``rf_climate`` needs climate predictors, a different signature, so it stays a module-level
helper rather than a trajectory baseline here.)
"""
from __future__ import annotations

from ..registry import BASELINES


@BASELINES.register("persistence")
def _persistence(series_THW, years, horizon):
    """Persistence = last observed map, held constant to the horizon."""
    return series_THW[-1]


@BASELINES.register("linear_trend")
def _linear_trend(series_THW, years, horizon):
    """Per-pixel OLS trend extrapolated to the horizon year."""
    from ..model import baselines as B
    return B.linear_trend(series_THW, years, horizon)

"""Validation: compare modelled AGB against published field ranges; assemble metric reports."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Published field AGB ranges (Mg/ha) for sanity checks (PLAN.md §4.2).
FIELD_AGB = {
    "bhitarkanika": {"ref": "Ghosh+21", "min": 49.0, "max": 666.0},
    "sundarbans": {"ref": "Banerjee+13", "min": 27.0, "max": 114.0},
}


def field_consistency(site_key: str, modelled_agb: np.ndarray) -> dict:
    """Fraction of modelled pixels inside the published field range; flags gross mismatch."""
    ref = FIELD_AGB.get(site_key)
    a = np.asarray(modelled_agb, float)
    a = a[~np.isnan(a)]
    if ref is None or a.size == 0:
        return {"site": site_key, "checked": False}
    inside = float(np.mean((a >= ref["min"]) & (a <= ref["max"])))
    return {"site": site_key, "checked": True, "ref": ref["ref"],
            "field_min": ref["min"], "field_max": ref["max"],
            "model_p05": float(np.percentile(a, 5)), "model_p95": float(np.percentile(a, 95)),
            "frac_in_range": inside,
            "pass": bool(inside > 0.5)}


def metrics_report(rows: list[dict]) -> pd.DataFrame:
    """Tidy a list of {module, site, metric, value} into a wide report."""
    return pd.DataFrame(rows)

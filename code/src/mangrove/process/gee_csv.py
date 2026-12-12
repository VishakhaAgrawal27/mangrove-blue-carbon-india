"""Parse GEE table exports (CSV with a `.geo` GeoJSON column) into tidy DataFrames
with explicit lon/lat columns."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..errors import ValidationError


def load_gee_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise ValidationError(f"GEE table not found: {path}",
                              hint="pull it from Drive (Drive.pull) first")
    try:
        df = pd.read_csv(path)
    except Exception as e:  # noqa: BLE001
        raise ValidationError(f"cannot read CSV {path}: {e}") from e
    if ".geo" in df.columns:
        lon, lat = [], []
        for g in df[".geo"]:
            try:
                coords = json.loads(g)["coordinates"]
                lon.append(float(coords[0])); lat.append(float(coords[1]))
            except Exception:  # noqa: BLE001
                lon.append(float("nan")); lat.append(float("nan"))
        df["lon"], df["lat"] = lon, lat
        df = df.drop(columns=[".geo"])
    drop = [c for c in ("system:index",) if c in df.columns]
    return df.drop(columns=drop)

#!/usr/bin/env python
"""Full P4-P8 end-to-end test on SYNTHETIC rasters/tables (no GEE/Drive/GPU needed).

Fabricates the exact file layout the P2/P3 exports would produce (feature stacks, extent
inputs, GEDI/label tables, FABDEM, VIIRS, climate CSVs, SOC), then runs the REAL runners
module1 -> module2 -> module3 -> module4 -> synthesis and asserts every deliverable lands.
This verifies the orchestration glue, not just the algorithms.

    python tests/synthetic_e2e.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config            # noqa: E402
from mangrove.state import Manifest                 # noqa: E402
from mangrove.logging_utils import setup_logging, get_logger  # noqa: E402

log = get_logger("e2e")
RNG = np.random.default_rng(0)

SITE = "pichavaram"
H = W = 24
S2_BANDS = ["B4", "B8", "NDVI", "NDMI", "VV", "VH", "elevation", "slope"]
LS_BANDS = ["SR_B4", "SR_B5", "NDVI", "NDWI", "elevation", "slope"]


class DummyDrive:
    """No-op Drive: push does nothing, pull is never needed (all files pre-created locally)."""
    def push(self, *a, **k):
        return None
    def pull(self, remote_rel, local):
        raise FileNotFoundError(f"DummyDrive cannot pull {remote_rel}")
    def ensure_root(self, *a, **k):
        return None


def _profile():
    from rasterio.transform import from_origin
    from rasterio.crs import CRS
    return dict(driver="GTiff", height=H, width=W, count=1, dtype="float32",
                crs=CRS.from_epsg(4326), transform=from_origin(79.76, 11.46, 0.0003, 0.0003),
                nodata=None)


def _write_tif(path, arr, bands=1):
    import rasterio
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        arr = arr[None]
    prof = _profile(); prof.update(count=arr.shape[0])
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype("float32"))
    return path


def _feature_stack(bands):
    base = RNG.normal(0.3, 0.1, (len(bands), H, W)).astype("float32")
    # make NDVI band mangrove-like (high in a blob)
    yy, xx = np.mgrid[0:H, 0:W]
    blob = np.exp(-((yy - 12) ** 2 + (xx - 12) ** 2) / 60.0)
    if "NDVI" in bands:
        base[bands.index("NDVI")] = (0.2 + 0.6 * blob).astype("float32")
    if "elevation" in bands:
        base[bands.index("elevation")] = (1.0 + 3.0 * (1 - blob)).astype("float32")
    return base


def build_synthetic(cfg, manifest):
    raw = cfg.path("data") / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    s2_years = list(range(cfg.raw["time"]["s2_start"], cfg.raw["time"]["s2_end"] + 1))
    ls_years = list(range(cfg.raw["time"]["landsat_start"], cfg.raw["time"]["landsat_end"] + 1))

    # labels table
    n = 400
    df = pd.DataFrame(RNG.normal(0.3, 0.1, (n, len(S2_BANDS))), columns=S2_BANDS)
    df["class"] = (df["NDVI"] > 0.35).astype(int)
    df["lon"] = 79.76 + RNG.uniform(0, 0.006, n)
    df["lat"] = 11.45 + RNG.uniform(0, 0.006, n)
    df.to_csv(raw / f"labels_{SITE}.csv", index=False)

    # GEDI tables (AGB ~ f(features)) — S2-feature (Module 2) and Landsat-feature (Module 4)
    g = pd.DataFrame(RNG.normal(0.3, 0.1, (n, len(S2_BANDS))), columns=S2_BANDS)
    g["agbd"] = (80 + 200 * g["NDVI"] + RNG.normal(0, 15, n)).clip(5, 400)
    g["lon"] = 79.76 + RNG.uniform(0, 0.006, n); g["lat"] = 11.45 + RNG.uniform(0, 0.006, n)
    g.to_csv(raw / f"gedi_{SITE}.csv", index=False)
    gl = pd.DataFrame(RNG.normal(0.3, 0.1, (n, len(LS_BANDS))), columns=LS_BANDS)
    gl["agbd"] = (80 + 200 * gl["NDVI"] + RNG.normal(0, 15, n)).clip(5, 400)
    gl["lon"] = 79.76 + RNG.uniform(0, 0.006, n); gl["lat"] = 11.45 + RNG.uniform(0, 0.006, n)
    gl.to_csv(raw / f"gedi_ls_{SITE}.csv", index=False)

    # S2 + Landsat feature stacks + manifest band metadata
    for y in s2_years:
        _write_tif(raw / f"feat_s2_{SITE}_{y}.tif", _feature_stack(S2_BANDS), len(S2_BANDS))
        manifest.mark_done(f"export.features_s2.{SITE}.{y}", checksum=False, meta={"bands": S2_BANDS})
    for y in ls_years:
        _write_tif(raw / f"feat_ls_{SITE}_{y}.tif", _feature_stack(LS_BANDS), len(LS_BANDS))
        manifest.mark_done(f"export.features_landsat.{SITE}.{y}", checksum=False, meta={"bands": LS_BANDS})

    # FABDEM, VIIRS, SOC
    _write_tif(raw / f"fabdem_{SITE}.tif", _feature_stack(["elevation", "slope"]), 2)
    _write_tif(raw / f"viirs_{SITE}.tif", RNG.uniform(0, 5, (1, H, W)).astype("float32"))
    soc = raw / "soc" / "maxwell_soc.tif"
    _write_tif(soc, np.full((1, H, W), 250.0, "float32"))
    manifest.mark_done("download.maxwell_soc", meta={"files": [str(soc)]})

    # climate CSVs (monthly, span baseline)
    dates = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
    pd.DataFrame({"date": dates.astype(str),
                  "temperature_2m": 300 + 3 * np.sin(np.arange(len(dates))),
                  "total_precipitation_sum": 0.1 + 0.05 * np.cos(np.arange(len(dates)))
                  }).to_csv(raw / f"climate_era5_{SITE}.csv", index=False)
    pd.DataFrame({"date": dates.astype(str),
                  "sst": 28 + 1.5 * np.sin(np.arange(len(dates)))
                  }).to_csv(raw / f"climate_oisst_{SITE}.csv", index=False)

    # PSMSL station (exercises the real relative-SLR-threshold path)
    psmsl = raw / "psmsl" / "205.rlrdata"
    psmsl.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{y};{7000 + (y-1990)*3.2:.1f};0;000" for y in range(1990, 2021)]
    psmsl.write_text("\n".join(lines))

    # IBTrACS minimal
    ib = pd.DataFrame({"LAT": list(11.45 + RNG.uniform(-1, 1, 20)),
                       "LON": list(79.76 + RNG.uniform(-1, 1, 20)),
                       "WMO_WIND": list(RNG.uniform(40, 120, 20))})
    header = pd.DataFrame([["deg"] * 3], columns=ib.columns)
    pd.concat([header, ib]).to_csv(raw / "ibtracs.NI.list.v04r01.csv", index=False)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mng_e2e_"))
    cfg = load_config()
    # shrink to a fast synthetic regime + temp scratch
    cfg.raw["paths"]["scratch_root"] = str(tmp)
    object.__setattr__(cfg, "scratch_root", tmp)
    cfg.raw["time"].update(s2_start=2021, s2_end=2024, landsat_start=2018,
                           landsat_end=2024, ndvi_trend_start=2018, baseline=[2018, 2022],
                           projection_years=[2030])
    cfg.raw["scenarios"] = ["ssp245"]
    cfg.raw["gcms"] = ["GFDL-ESM4"]
    cfg.raw["model"]["convlstm"].update(patch=24, channels=8, hidden=[8, 4], max_epochs=2,
                                        batch_size=2, patience=5, amp=False)
    cfg.ensure_dirs()
    setup_logging(cfg.path("logs"), run_name="e2e")
    manifest = Manifest(cfg.path("data") / "manifest.json")
    drive = DummyDrive()

    log.info("building synthetic inputs in %s", tmp)
    build_synthetic(cfg, manifest)

    from mangrove.runners import module1, module2, module3, module4, synthesis
    log.info("=== P4 Module 1 ===");  module1.run(cfg, manifest, drive, SITE)
    log.info("=== P5 Module 2 ===");  module2.run(cfg, manifest, drive, SITE)
    log.info("=== P6 Module 3 ===");  module3.run(cfg, manifest, drive, SITE)
    log.info("=== P7 Module 4 ===");  module4.run(cfg, manifest, drive, SITE, train=True, project=True)
    log.info("=== P8 synthesis ==="); synthesis.run(cfg, manifest, drive, [SITE])

    # assertions
    from mangrove import artifacts as A     # check via the path REGISTRY so deliverables can't drift
    checks = {
        "extent map": A.local("extent", cfg, site=SITE, year=2024),
        "density map": A.local("density", cfg, site=SITE, year=2024),
        "carbon map": A.local("carbon_total", cfg, site=SITE, year=2024),
        "AGB map": A.local("agb", cfg, site=SITE, year=2024),
        "MVI map": A.local("mvi", cfg, site=SITE),
        "projection": A.local("projection", cfg, site=SITE, scenario="ssp245", horizon=2030),
        "carbon_at_risk": A.local("carbon_at_risk", cfg),
        "scenario_summary": A.local("scenario_summary", cfg),
    }
    ok = True
    for name, p in checks.items():
        exists = Path(p).exists()
        print(f"  [{'OK' if exists else 'MISSING'}] {name}: {p}")
        ok = ok and exists
    car = pd.read_csv(checks["carbon_at_risk"]) if checks["carbon_at_risk"].exists() else None
    if car is not None:
        print(f"  carbon_at_risk rows: {len(car)}; columns: {list(car.columns)}")
        assert {"site", "scenario", "year", "delta_c", "priority_rank"} <= set(car.columns)
    print(f"\n{'ALL P4-P8 DELIVERABLES PRESENT' if ok else 'SOME DELIVERABLES MISSING'}")
    print(f"(synthetic workspace: {tmp})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

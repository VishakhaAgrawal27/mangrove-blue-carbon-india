#!/usr/bin/env python
"""End-to-end integration demo on SYNTHETIC data.

Exercises the entire modelling/analysis/viz stack (AGB ensemble + spatial CV, vulnerability
+ entropy weights + cyclone KDE, carbon, ConvLSTM forward+train for 2 epochs, carbon-at-risk,
figures) WITHOUT GEE auth or downloaded data. It proves the compute pipeline is wired and
produces real output files. Replace the synthetic generators with P2/P3 exports for the real run.

    python scripts/run_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mangrove.config import load_config  # noqa: E402
from mangrove.logging_utils import setup_logging, get_logger  # noqa: E402

log = get_logger("demo")
RNG = np.random.default_rng(0)


def synth_gedi_table(n=2000):
    """Synthetic GEDI footprint table with a plausible feature->AGB relationship."""
    feats = [f"f{i}" for i in range(10)]
    X = RNG.normal(0, 1, size=(n, 10))
    lon = 88.0 + RNG.uniform(0, 0.5, n)
    lat = 21.6 + RNG.uniform(0, 0.5, n)
    agb = (60 + 40 * X[:, 0] + 25 * np.maximum(X[:, 1], 0) + 10 * X[:, 2]
           + RNG.normal(0, 12, n)).clip(5, 400)
    df = pd.DataFrame(X, columns=feats)
    df["lon"], df["lat"], df["agbd"] = lon, lat, agb
    return df, feats


def main():
    cfg = load_config()
    cfg.ensure_dirs()
    setup_logging(cfg.path("logs"), run_name="demo")
    # demo artifacts are segregated under demo/ so they never mix with real results/figures
    out = cfg.path("outputs") / "demo"; out.mkdir(parents=True, exist_ok=True)
    fig = cfg.path("figures") / "demo"; fig.mkdir(parents=True, exist_ok=True)
    log.info("=== DEMO start (synthetic) ===")

    # ---- Module 2: AGB ensemble with spatial-block CV ----
    from mangrove.model.agb_ensemble import train_agb_ensemble, predict_agb
    df, feats = synth_gedi_table()
    res = train_agb_ensemble(df, feats, cfg=cfg.raw["model"],
                             model_path=cfg.path("models") / "demo_agb.pkl")
    log.info("AGB stacked CV: %s", res.cv_metrics["stack"])
    grid = RNG.normal(0, 1, size=(64 * 64, 10))
    agb_map, spread = predict_agb(res, grid)
    agb_map = agb_map.reshape(64, 64).clip(0, None)

    # ---- analysis: total carbon ----
    from mangrove.analysis.carbon import total_carbon, stock_megagrams
    soc_map = np.full_like(agb_map, 250.0)
    ctot = total_carbon(agb_map, soc_map, root_to_shoot=0.45)
    stock = stock_megagrams(ctot, pixel_area_m2=30 * 30)
    log.info("demo total carbon stock (Mg C): %.0f", stock)

    # ---- Module 3: vulnerability ----
    from mangrove.model.vulnerability import (composite_mvi, cyclone_kde, minmax,
                                              theil_sen_slope, mann_kendall)
    comps = np.column_stack([minmax(RNG.normal(0, 1, 200)) for _ in range(5)])
    mvi, w = composite_mvi(comps)
    log.info("entropy weights: %s", np.round(w, 3).tolist())
    grid_xy = np.column_stack([RNG.uniform(88, 89, 100), RNG.uniform(21.5, 22.5, 100)])
    track_xy = np.column_stack([RNG.uniform(88, 89, 30), RNG.uniform(21.5, 22.5, 30)])
    kde = cyclone_kde(grid_xy, track_xy, RNG.uniform(40, 130, 30))
    log.info("cyclone KDE range: [%.3g, %.3g]", kde.min(), kde.max())
    ts = theil_sen_slope(np.arange(2000, 2025), RNG.normal(0.5, 0.1, 25) - np.arange(25) * 0.005)
    s, p = mann_kendall(RNG.normal(0.5, 0.1, 25) - np.arange(25) * 0.01)
    log.info("Theil-Sen slope %.4f ; Mann-Kendall S=%.0f p=%.3f", ts, s, p)

    # ---- Module 4: ConvLSTM tiny train (2 epochs, CPU) ----
    from mangrove.model import convlstm
    T, C, H, W = 6, 8, 32, 32
    X = RNG.normal(0, 1, size=(8, T, C, H, W)).astype("float32")
    y_agb = X[:, -1, 0:1]; y_mask = (X[:, -1, 0:1] > 0).astype("float32")
    ds = convlstm.SeqDataset(X[:, :-1], y_agb, y_mask)
    model = convlstm.build_model(in_ch=C, hidden=(16, 8))
    cfg4 = dict(cfg.raw["model"]["convlstm"]); cfg4.update(max_epochs=2, batch_size=4, amp=False)
    convlstm.train(model, ds, ds, ckpt_path=cfg.path("models") / "demo_convlstm.pt", cfg=cfg4)
    pa, pm = convlstm.predict(model, X[:1, :-1])
    log.info("ConvLSTM forward OK, agb_pred shape %s", pa.shape)

    # ---- synthesis: carbon-at-risk ----
    from mangrove.analysis.carbon_at_risk import build_risk_table, scenario_summary
    recs = []
    for site in list(cfg.sites)[:4]:
        for scen in cfg.raw["scenarios"]:
            for yr in cfg.raw["time"]["projection_years"]:
                cc = RNG.uniform(1e5, 1e6)
                recs.append(dict(site=site, scenario=scen, year=yr, c_current=cc,
                                 c_projected=cc * RNG.uniform(0.7, 0.98),
                                 mvi=RNG.uniform(0.2, 0.9)))
    risk = build_risk_table(recs)
    risk.to_csv(out / "demo_carbon_at_risk.csv", index=False)
    scenario_summary(risk).to_csv(out / "demo_scenario_summary.csv", index=False)

    # ---- figures ----
    from mangrove.viz.figures import save_map, carbon_at_risk_bar
    save_map(agb_map, fig / "demo_agb_map.png", "Demo AGB (Mg/ha)", "viridis", cbar_label="Mg/ha")
    save_map(ctot, fig / "demo_total_carbon.png", "Demo total carbon (Mg C/ha)", "magma",
             cbar_label="Mg C/ha")
    carbon_at_risk_bar(risk, fig / "demo_car_bar.png", cfg.raw["scenarios"][-1],
                       cfg.raw["time"]["projection_years"][-1])

    log.info("=== DEMO complete. Outputs in %s and %s ===", out, fig)
    print("DEMO_OK")


if __name__ == "__main__":
    main()

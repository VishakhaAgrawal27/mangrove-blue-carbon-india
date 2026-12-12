"""Tests for the SOTA-review reviewer-win enhancements (all ADDITIVE sensitivities; validated
baselines unchanged): GEDI agbd_se propagation, carbon-fraction sensitivity, PCA/equal MVI weights."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_agb_ensemble_propagates_ref_se_into_spread():
    from mangrove.model.agb_ensemble import train_agb_ensemble, predict_agb
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(rng.normal(0.3, 0.1, (n, 3)), columns=["f1", "f2", "f3"])
    df["agbd"] = 50 + 100 * df["f1"] + rng.normal(0, 5, n)
    df["agbd_se"] = 10.0                          # constant reference SE -> RMS = 10
    df["lon"] = rng.uniform(0, 0.01, n); df["lat"] = rng.uniform(0, 0.01, n)
    res = train_agb_ensemble(df, ["f1", "f2", "f3"], cfg={"agb_rf_trees": 40},
                             block_km=1.0, n_folds=3)
    assert abs(res.ref_se - 10.0) < 1e-6                              # RMS of agbd_se captured
    _, spread = predict_agb(res, df[["f1", "f2", "f3"]].to_numpy())
    assert np.all(spread >= 10.0 - 1e-6)                              # quadrature floor = ref_se


def test_agb_ensemble_ref_se_zero_without_se_column():
    """No agbd_se column -> ref_se=0 -> spread is the pure ensemble disagreement (baseline unchanged)."""
    from mangrove.model.agb_ensemble import train_agb_ensemble
    rng = np.random.default_rng(1)
    n = 120
    df = pd.DataFrame(rng.normal(0.3, 0.1, (n, 3)), columns=["f1", "f2", "f3"])
    df["agbd"] = 50 + 80 * df["f1"] + rng.normal(0, 5, n)
    df["lon"] = rng.uniform(0, 0.01, n); df["lat"] = rng.uniform(0, 0.01, n)
    res = train_agb_ensemble(df, ["f1", "f2", "f3"], cfg={"agb_rf_trees": 40},
                             block_km=1.0, n_folds=3)
    assert res.ref_se == 0.0


def test_carbon_fraction_sensitivity_is_additive_and_scales():
    from mangrove.analysis.carbon import carbon_components, carbon_fraction_sensitivity
    agb = np.array([[100.0]]); soc = np.array([[50.0]])
    comp = carbon_components(agb, soc, root_to_shoot=0.4, carbon_fraction=0.47)
    sens = carbon_fraction_sensitivity(comp, 0.47, [0.458, 0.47, 0.498])
    assert abs(sens[0.47] - float(comp["c_total"][0, 0])) < 1e-6      # at primary CF = primary total
    assert sens[0.458] < sens[0.47] < sens[0.498]                     # biomass pools scale with CF
    # SOC (CF-independent) is preserved: difference is purely the biomass term
    assert sens[0.498] - sens[0.47] > 0


def test_pca_and_equal_weights_sum_to_one():
    from mangrove.model import vulnerability as V
    rng = np.random.default_rng(2)
    comps = rng.random((100, 4))
    for w in (V.equal_weights(comps), V.pca_weights(comps)):
        assert len(w) == 4 and abs(w.sum() - 1.0) < 1e-6
    assert np.allclose(V.equal_weights(comps), 0.25)

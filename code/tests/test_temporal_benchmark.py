"""The temporal benchmark harness produces a comparison row per model + persistence, on a real split."""
import numpy as np
import pytest

pytest.importorskip("torch")

from mangrove.analysis.temporal_benchmark import skill_metrics, benchmark_models


def test_skill_metrics_perfect_and_mean():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    valid = np.ones(4, bool)
    perfect = skill_metrics(y, y, valid)
    assert perfect["rmse"] == 0.0 and perfect["nse"] == 1.0
    # predicting the mean -> NSE 0
    mean_pred = np.full_like(y, y.mean())
    assert abs(skill_metrics(y, mean_pred, valid)["nse"]) < 1e-9


def test_benchmark_returns_row_per_model_plus_persistence():
    rng = np.random.default_rng(0)
    N, T, C, H, W = 12, 4, 8, 10, 10
    X = rng.random((N, T, C, H, W)).astype("float32")
    y_agb = X[:, -1, 0:1]
    y_mask = (y_agb > 0.4).astype("float32")
    Xin = X[:, :-1]
    cfg = dict(lr=1e-3, weight_decay=1e-5, batch_size=4, max_epochs=1, patience=5,
               alpha_agb=0.7, beta_mask=0.3, grad_clip=1.0, amp=False,
               hidden=(16, 16), kernel=3, simvp={"hidden": 16}, predrnn={"hidden": 16})
    df = benchmark_models(Xin, y_agb, y_mask, model_names=["convlstm", "simvp", "predrnn"],
                          model_cfg=cfg, in_ch=C, split_frac=0.7)
    assert set(df["model"]) == {"persistence", "convlstm", "simvp", "predrnn"}
    # every model produced finite RMSE; NN baselines have parameters, persistence has none
    assert df["rmse"].notna().all()
    assert int(df.loc[df.model == "persistence", "n_params"].iloc[0]) == 0
    assert (df.loc[df.model != "persistence", "n_params"] > 0).all()
    # sorted best-NSE first (descending), NaNs last
    nse = df["nse"].dropna().tolist()
    assert nse == sorted(nse, reverse=True)

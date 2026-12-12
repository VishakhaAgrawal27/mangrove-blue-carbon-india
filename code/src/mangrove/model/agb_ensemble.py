"""Module 2 — AGB stacking ensemble (RF + XGBoost + FCNN -> Ridge meta-learner).

Trains on the GEDI footprint table with 5-fold spatial-block CV (out-of-fold predictions
feed the meta-learner, preventing leakage). Saves a single picklable bundle. Idempotent:
if the saved model exists it is loaded instead of retrained.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger
from .spatial_cv import assign_blocks, block_folds

log = get_logger("agb")


def _metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[m], yhat[m]
    if y.size == 0:
        return dict(r2=np.nan, rmse=np.nan, rrmse=np.nan, mae=np.nan, n=0)
    err = yhat - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / ss) if ss > 0 else np.nan
    return dict(r2=r2, rmse=rmse, rrmse=float(rmse / y.mean()) if y.mean() else np.nan,
                mae=float(np.mean(np.abs(err))), n=int(y.size))


class _FCNN:
    """Small torch MLP regressor with standardization, early stopping."""

    def __init__(self, in_dim, hidden=(256, 128, 64), dropout=0.3, lr=1e-3,
                 epochs=200, batch=256, seed=42):
        self.cfg = dict(in_dim=in_dim, hidden=hidden, dropout=dropout, lr=lr,
                        epochs=epochs, batch=batch, seed=seed)
        self.mu = self.sd = None
        self.state = None

    def _build(self):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.cfg["seed"])
        layers, d = [], self.cfg["in_dim"]
        for h in self.cfg["hidden"]:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(self.cfg["dropout"])]
            d = h
        layers += [nn.Linear(d, 1)]
        return nn.Sequential(*layers)

    def fit(self, X, y, Xval=None, yval=None):
        import torch
        X = np.asarray(X, np.float32); y = np.asarray(y, np.float32).reshape(-1, 1)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xs = (X - self.mu) / self.sd
        net = self._build()
        opt = torch.optim.Adam(net.parameters(), lr=self.cfg["lr"])
        lossf = torch.nn.MSELoss()
        Xt, yt = torch.tensor(Xs), torch.tensor(y)
        best, best_state, patience, bad = np.inf, None, 20, 0
        n = len(Xt)
        for ep in range(self.cfg["epochs"]):
            net.train(); perm = torch.randperm(n)
            for i in range(0, n, self.cfg["batch"]):
                idx = perm[i:i + self.cfg["batch"]]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                out = net(Xt[idx]); loss = lossf(out, yt[idx]); loss.backward(); opt.step()
            if Xval is not None:
                net.eval()
                with torch.no_grad():
                    vs = (np.asarray(Xval, np.float32) - self.mu) / self.sd
                    pv = net(torch.tensor(vs)).numpy().ravel()
                vl = np.mean((pv - np.asarray(yval, float)) ** 2)
                if vl < best - 1e-4:
                    best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.state = {k: v.numpy() for k, v in net.state_dict().items()}
        self._net = net
        return self

    def predict(self, X):
        import torch
        net = self._rebuild()
        net.eval()
        Xs = (np.asarray(X, np.float32) - self.mu) / self.sd
        with torch.no_grad():
            return net(torch.tensor(Xs)).numpy().ravel()

    def _rebuild(self):
        import torch
        net = self._build()
        net.load_state_dict({k: torch.tensor(v) for k, v in self.state.items()})
        return net

    def __getstate__(self):
        d = dict(self.__dict__); d.pop("_net", None); return d

    def __setstate__(self, d):
        self.__dict__.update(d)


@dataclass
class EnsembleResult:
    meta: object
    base: dict
    feature_names: list
    cv_metrics: dict = field(default_factory=dict)
    ref_se: float = 0.0          # RMS GEDI L4A reference standard error (Mg/ha), propagated into the PI


def train_agb_ensemble(df, feature_names, *, label="agbd", lon_col="lon", lat_col="lat",
                       se_col="agbd_se", cfg=None, model_path: str | Path | None = None,
                       block_km=5.0, n_folds=5):
    """Train the stacking ensemble with spatial-block CV. Returns EnsembleResult.
    Idempotent: loads model_path if it exists."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    try:
        from xgboost import XGBRegressor
    except ImportError:
        XGBRegressor = None

    if model_path and Path(model_path).exists():
        with open(model_path, "rb") as f:
            cached = pickle.load(f)
        # Only reuse the cache if its feature set matches what we're being asked to train on — a stale
        # model from a different feature set would silently mispredict (or raise at inference). On a
        # mismatch, fall through and retrain (overwriting the stale cache).
        if list(getattr(cached, "feature_names", [])) == list(feature_names):
            log.info("loading existing AGB ensemble %s", model_path)
            return cached
        log.warning("cached AGB ensemble %s has %d features != %d requested -> retraining",
                    model_path, len(getattr(cached, "feature_names", [])), len(feature_names))

    X = df[feature_names].to_numpy(float)
    y = df[label].to_numpy(float)
    lon = df[lon_col].to_numpy(float); lat = df[lat_col].to_numpy(float)
    good = ~np.isnan(y) & np.all(np.isfinite(np.nan_to_num(X)), axis=1)
    # GEDI L4A reference SE (per-footprint): RMS over training footprints, propagated into the PI so
    # reported AGB uncertainty reflects the chained-model reference error, not just ensemble spread.
    ref_se = 0.0
    if se_col in df.columns:
        se = df[se_col].to_numpy(float)[good]
        if np.isfinite(se).any():
            ref_se = float(np.sqrt(np.nanmean(np.square(se))))
    X, y, lon, lat = X[good], y[good], lon[good], lat[good]
    if len(y) < 50:
        raise ValueError(f"too few valid GEDI samples to train ({len(y)})")

    blocks = assign_blocks(lon, lat, block_km)
    folds = list(block_folds(blocks, n_folds))
    n = len(y)
    oof = {k: np.full(n, np.nan) for k in ("rf", "xgb", "fcnn")}

    def make_models():
        rf = RandomForestRegressor(n_estimators=(cfg or {}).get("agb_rf_trees", 500),
                                   n_jobs=-1, random_state=42)
        xgb = (XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
                            subsample=0.8, n_jobs=-1, random_state=42)
               if XGBRegressor else None)
        fcnn = _FCNN(in_dim=X.shape[1])
        return rf, xgb, fcnn

    for fi, (tr, te) in enumerate(folds):
        rf, xgb, fcnn = make_models()
        rf.fit(X[tr], y[tr]); oof["rf"][te] = rf.predict(X[te])
        if xgb is not None:
            xgb.fit(X[tr], y[tr]); oof["xgb"][te] = xgb.predict(X[te])
        fcnn.fit(X[tr], y[tr], X[te], y[te]); oof["fcnn"][te] = fcnn.predict(X[te])
        log.info("fold %d/%d done (test n=%d)", fi + 1, len(folds), len(te))

    base_keys = [k for k in ("rf", "xgb", "fcnn") if not np.all(np.isnan(oof[k]))]
    Z = np.column_stack([oof[k] for k in base_keys])
    valid = ~np.any(np.isnan(Z), axis=1)
    meta = Ridge(alpha=1.0).fit(Z[valid], y[valid])

    cv_metrics = {k: _metrics(y, oof[k]) for k in base_keys}
    cv_metrics["stack"] = _metrics(y[valid], meta.predict(Z[valid]))
    log.info("AGB CV (spatial-block): stack=%s", cv_metrics["stack"])

    # refit base models on ALL data for deployment
    rf, xgb, fcnn = make_models()
    rf.fit(X, y)
    if xgb is not None:
        xgb.fit(X, y)
    fcnn.fit(X, y, X, y)
    base = {"rf": rf, "fcnn": fcnn}
    if xgb is not None:
        base["xgb"] = xgb

    result = EnsembleResult(meta=meta, base=base, feature_names=list(feature_names),
                            cv_metrics=cv_metrics, ref_se=ref_se)
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(result, f)
        log.info("saved AGB ensemble -> %s", model_path)
    return result


def predict_agb(result: EnsembleResult, X):
    """Wall-to-wall prediction + per-pixel interval (base-model spread)."""
    order = [k for k in ("rf", "xgb", "fcnn") if k in result.base]
    preds = {k: result.base[k].predict(np.asarray(X, float)) for k in order}
    Z = np.column_stack([preds[k] for k in order])
    mean = result.meta.predict(Z)
    # per-pixel interval = ensemble disagreement (epistemic) ⊕ GEDI reference SE (aleatoric), in quadrature
    spread = np.sqrt(Z.std(axis=1) ** 2 + getattr(result, "ref_se", 0.0) ** 2)
    return mean, spread

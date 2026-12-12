"""Default model implementations for each role, registered by name.

Role interfaces (the contract runners depend on):

  ExtentModel    : cv_metrics(df, feats, *, model_cfg) -> dict
                   fit(df, feats, *, model_cfg, model_path) -> bundle
                   classify(bundle, stack, feature_index) -> ndarray   # class/mask map
  AGBModel       : fit(df, feats, *, label, model_cfg, model_path) -> result   # result.cv_metrics
                   predict_raster(result, stack, feature_index) -> (agb, spread)
  TemporalModel  : build(*, in_ch, model_cfg) -> model
                   dataset(X, y_agb, y_mask) -> ds
                   train(model, train_ds, val_ds, *, ckpt_path, model_cfg, drive, drive_rel)
                   predict(model, X) -> (agb, mask)

The defaults below are *pure wrappers* over the existing ``model.*`` / ``process.inference``
functions — identical numerics, no behaviour change. A new model = a new class implementing the
same interface, registered under a new name, selected via ``model.roles`` in pipeline.yaml.
Runners never change. Heavy imports (sklearn / torch) are deferred into method bodies.
"""
from __future__ import annotations

from ..registry import EXTENT_MODELS, AGB_MODELS, TEMPORAL_MODELS


@EXTENT_MODELS.register("rf")
class RFExtent:
    """scikit-learn RandomForest extent classifier (Module 1 default)."""

    def cv_metrics(self, df, feats, *, model_cfg):
        from ..model import extent_rf
        return extent_rf.spatial_cv_metrics(
            df, feats, n_trees=model_cfg["rf_extent_trees"],
            block_km=model_cfg["spatial_block_km"], n_folds=model_cfg["cv_folds"])

    def fit(self, df, feats, *, model_cfg, model_path):
        from ..model import extent_rf
        return extent_rf.train_local(
            df, feats, n_trees=model_cfg["rf_extent_trees"], model_path=model_path)

    def classify(self, bundle, stack, feature_index):
        from ..process import inference as INF
        return INF.classify_raster(bundle, stack, feature_index=feature_index)


@AGB_MODELS.register("ensemble")
class EnsembleAGB:
    """RF+XGB+FCNN -> Ridge stacking ensemble (Module 2 / Module 4 AGB channel default)."""

    def fit(self, df, feats, *, label, model_cfg, model_path):
        from ..model.agb_ensemble import train_agb_ensemble
        return train_agb_ensemble(
            df, feats, label=label, cfg=model_cfg, model_path=model_path,
            block_km=model_cfg["spatial_block_km"], n_folds=model_cfg["cv_folds"])

    def predict_raster(self, result, stack, feature_index):
        from ..process import inference as INF
        return INF.agb_raster(result, stack, feature_index=feature_index)


@TEMPORAL_MODELS.register("convlstm")
class ConvLSTMTemporal:
    """ConvLSTM AGB-trajectory + climate-scenario projection (Module 4 default)."""

    def build(self, *, in_ch, model_cfg):
        from ..model import convlstm
        return convlstm.build_model(in_ch=in_ch, hidden=tuple(model_cfg["hidden"]),
                                    kernel=model_cfg["kernel"])

    def dataset(self, X, y_agb, y_mask):
        from ..model import convlstm
        return convlstm.SeqDataset(X, y_agb, y_mask)

    def train(self, model, train_ds, val_ds, *, ckpt_path, model_cfg, drive, drive_rel):
        from ..model import convlstm
        return convlstm.train(model, train_ds, val_ds, ckpt_path=ckpt_path,
                              cfg=model_cfg, drive=drive, drive_rel=drive_rel)

    def predict(self, model, X):
        from ..model import convlstm
        return convlstm.predict(model, X)


class _ConvLSTMTrainMixin:
    """Reuse the ConvLSTM dataset/train/predict (architecture-agnostic) for the modern baselines —
    they share the (B,T,C,H,W) -> (agb, mask) contract, so only ``build`` differs."""

    def dataset(self, X, y_agb, y_mask):
        from ..model import convlstm
        return convlstm.SeqDataset(X, y_agb, y_mask)

    def train(self, model, train_ds, val_ds, *, ckpt_path, model_cfg, drive, drive_rel):
        from ..model import convlstm
        return convlstm.train(model, train_ds, val_ds, ckpt_path=ckpt_path,
                              cfg=model_cfg, drive=drive, drive_rel=drive_rel)

    def predict(self, model, X):
        from ..model import convlstm
        return convlstm.predict(model, X)


@TEMPORAL_MODELS.register("simvp")
class SimVPTemporal(_ConvLSTMTrainMixin):
    """SimVP (Gao 2022) recurrent-free CNN — reviewer baseline vs the primary ConvLSTM."""

    def build(self, *, in_ch, model_cfg):
        from ..model import spatiotemporal
        sc = model_cfg.get("simvp", {})
        return spatiotemporal.build_simvp(in_ch=in_ch, hidden=sc.get("hidden", 64),
                                          n_trans=sc.get("n_trans", 3), kernel=sc.get("kernel", 3))


@TEMPORAL_MODELS.register("predrnn")
class PredRNNTemporal(_ConvLSTMTrainMixin):
    """PredRNN (Wang 2017) spatiotemporal-LSTM — reviewer baseline vs the primary ConvLSTM."""

    def build(self, *, in_ch, model_cfg):
        from ..model import spatiotemporal
        pc = model_cfg.get("predrnn", {})
        return spatiotemporal.build_predrnn(in_ch=in_ch, hidden=pc.get("hidden", 64),
                                            layers=pc.get("layers", 2), kernel=pc.get("kernel", 3))

"""Module 1 — mangrove extent Random Forest.

Two paths:
  * GEE server-side `ee.Classifier.smileRandomForest` for wall-to-wall annual masks.
  * Local scikit-learn for diagnostics, spatial-block CV metrics, feature importance.
Canopy-density stratification (NDVI->cover) included.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger
from .spatial_cv import assign_blocks, block_folds

log = get_logger("extent")


# ---------- GEE server-side ----------
def gee_train_classifier(samples, feature_names, n_trees=200, class_band="class"):
    import ee
    return ee.Classifier.smileRandomForest(n_trees).train(
        features=samples, classProperty=class_band, inputProperties=feature_names)


def gee_classify(feature_image, classifier, feature_names):
    return feature_image.select(feature_names).classify(classifier)


def gee_canopy_density(ndvi_img, ndvi_open=0.3, ndvi_mod=0.5, ndvi_dense=0.7):
    """3-class FSI density from NDVI thresholds (calibrate to GEDI cover where available)."""
    import ee
    d = (ndvi_img.gt(ndvi_open).toInt()
         .add(ndvi_img.gt(ndvi_mod).toInt())
         .add(ndvi_img.gt(ndvi_dense).toInt()))  # 0..3
    return d.rename("density")


# ---------- local sklearn ----------
def spatial_cv_metrics(df, feature_names, *, label="class", lon_col="lon", lat_col="lat",
                       block_km=5.0, n_folds=5, n_trees=200):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import cohen_kappa_score, f1_score

    X = df[feature_names].to_numpy(float)
    y = df[label].to_numpy(int)
    lon = df[lon_col].to_numpy(float); lat = df[lat_col].to_numpy(float)
    good = np.all(np.isfinite(np.nan_to_num(X)), axis=1)
    X, y, lon, lat = X[good], y[good], lon[good], lat[good]
    blocks = assign_blocks(lon, lat, block_km)
    oa, kappa, f1 = [], [], []
    for tr, te in block_folds(blocks, n_folds):
        clf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=42,
                                     class_weight="balanced")
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        oa.append(float((pred == y[te]).mean()))
        kappa.append(float(cohen_kappa_score(y[te], pred)))
        f1.append(float(f1_score(y[te], pred, average="macro", zero_division=0)))
    return dict(OA=float(np.mean(oa)), Kappa=float(np.mean(kappa)), F1=float(np.mean(f1)),
                n_folds=len(oa))


def train_local(df, feature_names, *, label="class", n_trees=200, model_path=None):
    from sklearn.ensemble import RandomForestClassifier
    if model_path and Path(model_path).exists():
        with open(model_path, "rb") as f:
            return pickle.load(f)
    X = df[feature_names].to_numpy(float); y = df[label].to_numpy(int)
    good = np.all(np.isfinite(np.nan_to_num(X)), axis=1)
    clf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=42,
                                 class_weight="balanced").fit(X[good], y[good])
    bundle = {"clf": clf, "features": list(feature_names),
              "importance": dict(zip(feature_names, clf.feature_importances_))}
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(bundle, f)
    return bundle

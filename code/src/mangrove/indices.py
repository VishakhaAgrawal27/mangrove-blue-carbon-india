"""Spectral indices.

Two parallel implementations kept in lockstep:
  * pure NumPy functions (unit-tested offline, used on exported arrays)
  * GEE ee.Image expressions (used server-side)

Band naming is sensor-agnostic: we pass NIR/RED/GREEN/BLUE/SWIR1/NIR_narrow so the same
math serves Sentinel-2 (B8/B4/B3/B2/B11/B8A) and Landsat (SR_B5/B4/B3/B2/B6, no narrow-NIR).
MVI needs the narrow-NIR (S2 B8A) and is therefore S2-only (returns NaN if absent).
"""
from __future__ import annotations

import numpy as np


def _safe_div(num, den):
    den = np.where(den == 0, np.nan, den)
    return num / den


# ---- pure NumPy (arrays) -------------------------------------------------
def ndvi(nir, red):
    return _safe_div(nir - red, nir + red)


def evi(nir, red, blue):
    return 2.5 * _safe_div(nir - red, nir + 6.0 * red - 7.5 * blue + 1.0)


def ndwi(green, nir):
    return _safe_div(green - nir, green + nir)


def cmri(nir, red, green):
    return ndvi(nir, red) - ndwi(green, nir)


def savi(nir, red, L=0.5):
    return (1.0 + L) * _safe_div(nir - red, nir + red + L)


def ndmi(nir, swir1):
    return _safe_div(nir - swir1, nir + swir1)


def mvi(nir_narrow, green, swir1):
    """Baloloy et al. 2020 robust variant: |NIRn - Green| / |SWIR1 - Green|. S2-only."""
    if nir_narrow is None:
        return np.full_like(np.asarray(green, dtype=float), np.nan)
    return _safe_div(np.abs(nir_narrow - green), np.abs(swir1 - green))


def compute_all(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """bands keys: nir, red, green, blue, swir1, optional nir_narrow. Missing -> skip."""
    out: dict[str, np.ndarray] = {}
    b = bands
    if {"nir", "red"} <= b.keys():
        out["NDVI"] = ndvi(b["nir"], b["red"])
        out["SAVI"] = savi(b["nir"], b["red"])
    if {"nir", "red", "blue"} <= b.keys():
        out["EVI"] = evi(b["nir"], b["red"], b["blue"])
    if {"green", "nir"} <= b.keys():
        out["NDWI"] = ndwi(b["green"], b["nir"])
    if {"nir", "red", "green"} <= b.keys():
        out["CMRI"] = cmri(b["nir"], b["red"], b["green"])
    if {"nir", "swir1"} <= b.keys():
        out["NDMI"] = ndmi(b["nir"], b["swir1"])
    if {"green", "swir1"} <= b.keys() and b.get("nir_narrow") is not None:
        out["MVI"] = mvi(b["nir_narrow"], b["green"], b["swir1"])
    return out


# ---- GEE ee.Image --------------------------------------------------------
# band_map: logical name -> actual band name in the image.
def gee_indices(image, band_map: dict[str, str], which: list[str] | None = None):
    """Return ee.Image of the requested indices appended. Requires ee initialized."""
    import ee  # local import: module stays importable without ee for the NumPy path

    bm = band_map
    def B(name):  # noqa: N802
        return image.select(bm[name])

    defs = {}
    if "nir" in bm and "red" in bm:
        defs["NDVI"] = image.normalizedDifference([bm["nir"], bm["red"]]).rename("NDVI")
        defs["SAVI"] = image.expression(
            "1.5*(NIR-RED)/(NIR+RED+0.5)", {"NIR": B("nir"), "RED": B("red")}).rename("SAVI")
    if {"nir", "red", "blue"} <= bm.keys():
        defs["EVI"] = image.expression(
            "2.5*(NIR-RED)/(NIR+6*RED-7.5*BLUE+1)",
            {"NIR": B("nir"), "RED": B("red"), "BLUE": B("blue")}).rename("EVI")
    if {"green", "nir"} <= bm.keys():
        defs["NDWI"] = image.normalizedDifference([bm["green"], bm["nir"]]).rename("NDWI")
    if {"nir", "red", "green"} <= bm.keys():
        cmri_img = (image.normalizedDifference([bm["nir"], bm["red"]])
                    .subtract(image.normalizedDifference([bm["green"], bm["nir"]]))).rename("CMRI")
        defs["CMRI"] = cmri_img
    if {"nir", "swir1"} <= bm.keys():
        defs["NDMI"] = image.normalizedDifference([bm["nir"], bm["swir1"]]).rename("NDMI")
    if {"green", "swir1", "nir_narrow"} <= bm.keys():
        defs["MVI"] = image.expression(
            "abs(NIRn-GREEN)/abs(SWIR1-GREEN)",
            {"NIRn": B("nir_narrow"), "GREEN": B("green"), "SWIR1": B("swir1")}).rename("MVI")

    names = which or list(defs.keys())
    bands = [defs[n] for n in names if n in defs]
    return ee.Image.cat(bands) if bands else ee.Image()


# Sensor band maps (surface-reflectance band names)
S2_BANDS = {"blue": "B2", "green": "B3", "red": "B4", "nir": "B8",
            "nir_narrow": "B8A", "swir1": "B11", "swir2": "B12"}
# Full S2 spectral feature set (PLAN §4.1: 10 bands incl. red-edge B5/B6/B7, valuable for
# mangrove density discrimination). Used for the .select() that builds the feature stack;
# S2_BANDS above carries only the logical names the index math needs.
S2_SPECTRAL = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
LANDSAT_BANDS = {"blue": "SR_B2", "green": "SR_B3", "red": "SR_B4", "nir": "SR_B5",
                 "swir1": "SR_B6", "swir2": "SR_B7"}  # no narrow-NIR -> no MVI

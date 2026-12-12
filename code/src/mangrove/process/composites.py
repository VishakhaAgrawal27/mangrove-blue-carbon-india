"""Server-side GEE composite + feature builders (Sentinel-2, Sentinel-1, Landsat).

All functions return ee.Image / ee.ImageCollection and run entirely on GEE servers.
Cloud masking and harmonization follow PLAN.md §4.1 / §4.4.
"""
from __future__ import annotations

from ..indices import LANDSAT_BANDS, S2_BANDS, S2_SPECTRAL, gee_indices


# ---------------- Sentinel-2 ----------------
def s2_mask_clouds(img, cloudprob_img, max_prob=20):
    """Mask using s2cloudless prob < max_prob AND SCL in {veg,soil,water,snow}."""
    import ee
    scl = img.select("SCL")
    scl_ok = scl.remap([4, 5, 6, 11], [1, 1, 1, 1], 0)
    prob_ok = cloudprob_img.select("probability").lt(max_prob)
    return img.updateMask(scl_ok).updateMask(prob_ok)


def s2_scale(img):
    """Scale S2 SR to reflectance (0-1) for the optical bands."""
    optical = img.select("B.*").multiply(0.0001)
    return img.addBands(optical, overwrite=True)


def s2_seasonal_composite(cfg, region, year: int, months: list[int]):
    """Median S2 composite for a season, with indices appended."""
    import ee
    ds = cfg.datasets["gee"]
    start = ee.Date.fromYMD(year, months[0], 1)
    end = ee.Date.fromYMD(year, months[-1], 1).advance(1, "month")
    s2 = (ee.ImageCollection(ds["s2_sr"]["id"])
          .filterBounds(region).filterDate(start, end)
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80)))
    prob = (ee.ImageCollection(ds["s2_cloudprob"]["id"])
            .filterBounds(region).filterDate(start, end))
    joined = ee.Join.saveFirst("cloud").apply(
        primary=s2, secondary=prob,
        condition=ee.Filter.equals(leftField="system:index", rightField="system:index"))

    def _mask(img):
        img = ee.Image(img)
        return s2_mask_clouds(img, ee.Image(img.get("cloud")))

    masked = ee.ImageCollection(joined).map(_mask).map(s2_scale)
    comp = masked.select(S2_SPECTRAL).median()
    # A season with no cloud-free scenes (e.g. monsoon JAS, or sparse early-mission years) yields
    # a BAND-LESS median, which crashes the index math downstream with "No band named 'B8'.
    # Available band names: []" (and would break the whole feature stack for that site-year).
    # Substitute a fully-masked but band-complete template so the schema is identical across
    # seasons: masked pixels are honest no-data — per-pixel reducers (the intra-annual NDVI
    # stats) and wall-to-wall inference simply skip them; nothing is fabricated. (PLAN §4.1)
    template = (ee.Image.cat([ee.Image.constant(0).rename(b) for b in S2_SPECTRAL])
                .toFloat().updateMask(ee.Image.constant(0)))
    comp = ee.Image(ee.Algorithms.If(comp.bandNames().size().gt(0), comp, template))
    idx = gee_indices(comp, S2_BANDS, which=["NDVI", "EVI", "MVI", "NDMI"])
    return comp.addBands(idx)


# ---------------- Sentinel-1 ----------------
def s1_seasonal_composite(cfg, region, year: int, months: list[int]):
    import ee
    ds = cfg.datasets["gee"]
    start = ee.Date.fromYMD(year, months[0], 1)
    end = ee.Date.fromYMD(year, months[-1], 1).advance(1, "month")
    s1 = (ee.ImageCollection(ds["s1_grd"]["id"])
          .filterBounds(region).filterDate(start, end)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select(["VV", "VH"]))
    med = s1.median()
    ratio = med.select("VV").subtract(med.select("VH")).rename("VVVH")  # dB difference = ratio
    return med.addBands(ratio)


# ---------------- Landsat (Module 4) ----------------
_LS_SCALE = 0.0000275
_LS_OFFSET = -0.2

# Per-sensor SR band designations differ between TM/ETM+ (L4/5/7) and OLI (L8/9):
#   TM/ETM+  : B1 blue, B2 green, B3 red, B4 NIR, B5 SWIR1, B6 thermal, B7 SWIR2
#   OLI/TIRS : B1 aerosol, B2 blue, B3 green, B4 red, B5 NIR, B6 SWIR1, B7 SWIR2
# We rename each sensor's six optical bands to common logical names so the rest of the
# pipeline (harmonization, indices, features) is sensor-agnostic. (Bugfix: the old code used
# OLI names SR_B2..SR_B7 for ALL sensors, so every L5/L7 scene errored on 'SR_B6'.)
_LS_COMMON = ["blue", "green", "red", "nir", "swir1", "swir2"]
_LS_TM_SRC = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]   # L4/5/7 TM/ETM+
_LS_OLI_SRC = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]  # L8/9 OLI
_LS_IDENTITY = {k: k for k in _LS_COMMON}  # band_map for gee_indices on common-named image


def landsat_scale_mask(img, sensor):
    """Scale C2 L2 SR, mask clouds/shadows/cirrus via QA_PIXEL, and rename the six optical
    bands to the common scheme. Returns an image with exactly [blue,green,red,nir,swir1,swir2]."""
    import ee
    qa = img.select("QA_PIXEL")
    cloud = qa.bitwiseAnd(1 << 3).neq(0)
    shadow = qa.bitwiseAnd(1 << 4).neq(0)
    cirrus = qa.bitwiseAnd(1 << 2).neq(0)   # meaningful for OLI; harmless (unset) for TM/ETM+
    mask = cloud.Or(shadow).Or(cirrus).Not()
    src = _LS_TM_SRC if sensor in ("L5", "L7") else _LS_OLI_SRC
    sr = img.select(src).multiply(_LS_SCALE).add(_LS_OFFSET).rename(_LS_COMMON)
    return sr.updateMask(mask)


def _harmonize_etm_to_oli(img):
    """Roy et al. 2016 OLS coefficients (ETM+ -> OLI), applied on the common-named bands
    in order [blue,green,red,nir,swir1,swir2]."""
    import ee
    slopes = ee.Image.constant([0.9785, 0.9542, 0.9825, 1.0073, 1.0171, 0.9949])
    inters = ee.Image.constant([-0.0095, -0.0016, -0.0022, -0.0021, -0.0030, 0.0029])
    return img.multiply(slopes).add(inters).rename(_LS_COMMON)


def landsat_annual_composite(cfg, region, year: int):
    """Cross-sensor harmonized Landsat annual median with indices (NDVI..NDMI)."""
    import ee
    ds = cfg.datasets["gee"]
    start = ee.Date.fromYMD(year, 1, 1)
    end = ee.Date.fromYMD(year, 12, 31)

    def prep(coll_id, sensor):
        coll = (ee.ImageCollection(coll_id).filterBounds(region).filterDate(start, end)
                .map(lambda im: landsat_scale_mask(im, sensor)))
        if sensor in ("L5", "L7"):  # bring TM/ETM+ onto the OLI scale
            coll = coll.map(_harmonize_etm_to_oli)
        return coll

    colls = []
    if year <= 2013:
        colls.append(prep(ds["landsat5"]["id"], "L5"))
    if year >= 1999:
        colls.append(prep(ds["landsat7"]["id"], "L7"))
    if year >= 2013:
        colls.append(prep(ds["landsat8"]["id"], "L8"))
    if year >= 2021:
        colls.append(prep(ds["landsat9"]["id"], "L9"))
    merged = colls[0]
    for c in colls[1:]:
        merged = merged.merge(c)
    # Mixed-sensor years (e.g. 2019-2022: harmonized L7 + unharmonized L8/L9) put images with
    # different inferred float value-ranges in one collection, which makes median()/sample()
    # reject it as non-homogeneous. Cast every scene to plain float32 BEFORE reducing.
    merged = merged.select(_LS_COMMON).map(lambda im: im.toFloat())
    comp = merged.median()
    # Same empty-collection guard as the S2 seasonal composite: a year with no usable Landsat
    # scenes would yield a band-less median and crash the index math. Substitute a band-complete
    # fully-masked template (honest no-data) so Module-4 sequence assembly keeps a stable schema.
    template = (ee.Image.cat([ee.Image.constant(0).rename(b) for b in _LS_COMMON])
                .toFloat().updateMask(ee.Image.constant(0)))
    comp = ee.Image(ee.Algorithms.If(comp.bandNames().size().gt(0), comp, template))
    idx = gee_indices(comp, _LS_IDENTITY, which=["NDVI", "EVI", "NDWI", "CMRI", "SAVI", "NDMI"])
    return comp.addBands(idx)

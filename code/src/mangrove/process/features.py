"""Server-side assembly of the 30-feature image (PLAN.md §4.1) for Module 1/2.

Combines S2 seasonal medians + indices + GLCM texture + S1 + GEDI rh98 + FABDEM elev/slope
into one ee.Image used for (a) label sampling, (b) GEDI footprint sampling, (c) wall-to-wall
inference. Landsat-feature variant (fewer bands, no MVI) serves Module 4.
"""
from __future__ import annotations

from ..indices import LANDSAT_BANDS, S2_BANDS, S2_SPECTRAL, gee_indices
from . import composites as C


def _glcm(image, band, prefix, size=5):
    """GLCM texture (contrast, entropy, correlation, homogeneity) on an 8-bit version of `band`."""
    import ee
    g = image.select(band)
    gint = g.multiply(255).toInt().rename(band)
    tex = gint.glcmTexture(size=size)
    sel = {f"{band}_contrast": f"{prefix}_contrast",
           f"{band}_ent": f"{prefix}_entropy",
           f"{band}_corr": f"{prefix}_correlation",
           f"{band}_idm": f"{prefix}_homogeneity"}
    avail = tex.bandNames()
    out_bands = []
    for src, dst in sel.items():
        out_bands.append(ee.Algorithms.If(avail.contains(src),
                                          tex.select([src], [dst]), ee.Image(0).rename(dst)))
    return ee.Image.cat(out_bands)


def _fabdem_elev_slope(cfg):
    """FABDEM elevation + slope as two ee.Images. The mosaic must carry FABDEM's own
    projection or ee.Terrain.slope returns an all-masked image (mosaics drop projection)."""
    import ee
    ic = ee.ImageCollection(cfg.datasets["gee"]["fabdem"]["id"])
    dem = ic.mosaic().setDefaultProjection(ic.first().projection()).rename("elevation")
    slope = ee.Terrain.slope(dem).rename("slope")
    return dem, slope


def s2_s1_feature_image(cfg, region, year: int):
    """30-feature ee.Image for one site-year (Sentinel-2/Sentinel-1 era)."""
    import ee
    seasons = cfg.raw["seasons"]
    # Growing-season composite (use OND+JFM medians merged) as the spectral base.
    base = C.s2_seasonal_composite(cfg, region, year, seasons["OND"])
    # intra-annual NDVI stats across the four seasonal medians
    ndvis = []
    for s, months in seasons.items():
        comp = C.s2_seasonal_composite(cfg, region, year, months)
        ndvis.append(comp.select("NDVI").rename(f"NDVI_{s}"))
    ndvi_stack = ee.Image.cat(ndvis)
    ndvi_stats = ee.Image.cat([
        ndvi_stack.reduce(ee.Reducer.mean()).rename("NDVI_mean"),
        ndvi_stack.reduce(ee.Reducer.stdDev()).rename("NDVI_std"),
        ndvi_stack.reduce(ee.Reducer.max()).rename("NDVI_max"),
        ndvi_stack.reduce(ee.Reducer.min()).rename("NDVI_min"),
    ])
    # texture on NIR (B8) and S1 VV
    s2_tex = _glcm(base, "B8", "B8")
    s1 = C.s1_seasonal_composite(cfg, region, year, seasons["JAS"])  # monsoon SAR
    s1_tex = _glcm(s1.select("VV").unitScale(-25, 0), "VV", "VV")
    # GEDI rh98 (mean of quality footprints over the era). GEDI footprints are sparse, so
    # spread them with a focal mean and unmask(0) — otherwise stratifiedSample(dropNulls=True)
    # would drop every pixel lacking a GEDI return (the table came back empty before this fix).
    rh98 = (ee.ImageCollection(cfg.datasets["gee"]["gedi_l2a"]["id"])
            .filterBounds(region).filterDate(cfg.raw["time"]["gedi_start"], cfg.raw["time"]["gedi_end"])
            .map(lambda im: im.updateMask(im.select("quality_flag").eq(1)))
            .select("rh98").mean()
            .focal_mean(radius=90, units="meters").unmask(0).rename("rh98"))
    dem, slope = _fabdem_elev_slope(cfg)

    feat = (base.select(S2_SPECTRAL + ["NDVI", "EVI", "MVI", "NDMI"])
            .addBands(ndvi_stats).addBands(s2_tex)
            .addBands(s1.select(["VV", "VH", "VVVH"])).addBands(s1_tex)
            .addBands(rh98).addBands(dem).addBands(slope))
    return feat.toFloat()


def landsat_feature_image(cfg, region, year: int):
    """Reduced Landsat feature image for Module 4 (no MVI / red-edge)."""
    import ee
    comp = C.landsat_annual_composite(cfg, region, year)
    dem, slope = _fabdem_elev_slope(cfg)
    return comp.addBands(dem).addBands(slope).toFloat()

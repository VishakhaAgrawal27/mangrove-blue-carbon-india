"""Per-site geometry / AOI construction.

Pure-Python helpers (bbox math, buffer in degrees) are testable offline. The GEE AOI
builder (operational AOI = GMW2020 ∪ RF-mangrove, dilated by buffer) needs ee.
"""
from __future__ import annotations

import math

from .config import Site


def km_to_deg_lat(km: float) -> float:
    return km / 110.574


def km_to_deg_lon(km: float, lat: float) -> float:
    # 1 deg lon = 111.320*cos(lat) km
    denom = 111.320 * max(math.cos(math.radians(lat)), 1e-6)
    return km / denom


def buffered_bbox(site: Site, buffer_km: float) -> tuple[float, float, float, float]:
    lon0, lat0, lon1, lat1 = site.bbox
    latc = 0.5 * (lat0 + lat1)
    dlat = km_to_deg_lat(buffer_km)
    dlon = km_to_deg_lon(buffer_km, latc)
    return (lon0 - dlon, lat0 - dlat, lon1 + dlon, lat1 + dlat)


def bbox_area_km2(bbox: tuple[float, float, float, float]) -> float:
    lon0, lat0, lon1, lat1 = bbox
    latc = 0.5 * (lat0 + lat1)
    w = abs(lon1 - lon0) * 111.320 * math.cos(math.radians(latc))
    h = abs(lat1 - lat0) * 110.574
    return w * h


# ---- GEE ----
def ee_rectangle(bbox: tuple[float, float, float, float]):
    import ee
    lon0, lat0, lon1, lat1 = bbox
    return ee.Geometry.Rectangle([lon0, lat0, lon1, lat1], proj="EPSG:4326", geodesic=False)


def operational_mask(cfg, buffer_km: float):
    """ee.Image: the operational analysis AOI as a RASTER mask.

    1 where a pixel lies within `buffer_km` of any GMW-2020 mangrove pixel (i.e. the
    GMW-2020 mangrove footprint dilated by `buffer_km`), masked elsewhere. This is the
    robust, vectorization-free realisation of the operational AOI (cf. `operational_aoi`,
    which vectorises GMW and is fragile at scale). Apply with `image.updateMask(mask)` so
    every spatial export / sample is restricted to the mangrove + halo domain rather than
    the full rectangular bbox (open ocean + far-inland pixels are dropped).

    Distance is computed with `fastDistanceTransform` in GMW's own ~25 m projection; its
    default 256-pixel neighbourhood (~6.4 km) comfortably covers the 2 km dilation.
    """
    import ee
    ds = cfg.datasets["gee"]
    mang = ee.ImageCollection(ds["gmw_2020"]["id"]).mosaic().gt(0).unmask(0)  # 1=mangrove,0=else
    px = ee.Image.pixelArea().sqrt()                                          # metres/side
    dist_to_mang = mang.fastDistanceTransform().sqrt().multiply(px)          # 0 inside mangrove
    return dist_to_mang.lte(buffer_km * 1000.0).selfMask().rename("aoi")


def operational_aoi(site: Site, cfg, buffer_km: float):
    """ee.Geometry: GMW-2020 mangrove pixels within the site bbox, dilated by buffer_km.
    Falls back to the buffered bbox if GMW has no pixels (e.g. tiny/edge sites)."""
    import ee
    rect = ee_rectangle(site.bbox)
    # GMW 2020 is a tiled ImageCollection (band 'b1'==mangrove) — mosaic to one image.
    gmw = ee.ImageCollection(cfg.datasets["gee"]["gmw_2020"]["id"]).mosaic().gt(0).selfMask()
    # vectorize at coarse scale for a buffer geometry; tolerate empty
    try:
        vec = gmw.clip(rect).reduceToVectors(
            geometry=rect, scale=100, maxPixels=1e9,
            geometryType="polygon", bestEffort=True, tileScale=16)
        buffered = vec.geometry().buffer(buffer_km * 1000)
        return ee.Algorithms.If(
            vec.size().gt(0), buffered.intersection(rect.buffer(buffer_km * 1000), 1),
            ee_rectangle(buffered_bbox(site, buffer_km)))
    except Exception:  # noqa: BLE001
        return ee_rectangle(buffered_bbox(site, buffer_km))

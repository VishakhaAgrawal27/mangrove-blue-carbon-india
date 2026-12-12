"""Training-label FeatureCollection for Module 1 (mangrove vs non-mangrove).

Positives = GMW 2020 (10 m) ∩ AOI. Negatives = WorldCover classes, stratified, with a 50 m
boundary buffer excluded to avoid edge contamination (PLAN.md §4.1). Server-side (GEE).
"""
from __future__ import annotations


def label_image(cfg, region, edge_buffer_m: float = 50.0):
    """ee.Image with band 'class' (1=mangrove, 0=non-mangrove); pixels within
    `edge_buffer_m` of the mangrove↔non-mangrove boundary are masked out (both sides)
    to avoid edge contamination (PLAN.md §4.1). Negatives are restricted to the
    WorldCover negative classes so unclassified/no-data pixels stay unlabelled.
    """
    import ee
    ds = cfg.datasets["gee"]
    # GMW 2020 is a tiled ImageCollection (band 'b1'==mangrove) — mosaic to one image.
    mang = ee.ImageCollection(ds["gmw_2020"]["id"]).mosaic().gt(0).unmask(0)  # 1=mangrove, 0=else
    wc = ee.ImageCollection(ds["worldcover"]["id"]).first().select("Map")
    # neg==1 where pixel is one of the WorldCover negative classes, else 0.
    neg = wc.remap(cfg.datasets["worldcover_neg_classes"],
                   [1] * len(cfg.datasets["worldcover_neg_classes"]), 0)

    # Label: 1 = mangrove; 0 = confirmed non-mangrove (WorldCover neg & not mangrove);
    # everything else (e.g. no-data, non-negative WC classes) is left unlabelled (masked).
    is_pos = mang.eq(1)
    is_neg = mang.eq(0).And(neg.eq(1))
    labels = ee.Image(0).where(is_pos, 1).rename("class").updateMask(is_pos.Or(is_neg))

    # Edge-buffer exclusion: a pixel is "near boundary" if it lies within edge_buffer_m
    # of the OTHER class. For a mangrove pixel that means distance to nearest non-mangrove;
    # for a non-mangrove pixel, distance to nearest mangrove. This trims a symmetric strip
    # around the edge WITHOUT deleting the (interior) positive/negative cores.
    px = ee.Image.pixelArea().sqrt()  # metres per pixel side
    dist_to_mang = mang.fastDistanceTransform().sqrt().multiply(px)       # 0 inside mangrove
    dist_to_nonmang = mang.Not().fastDistanceTransform().sqrt().multiply(px)  # 0 outside mangrove
    near_edge = (is_pos.And(dist_to_nonmang.lt(edge_buffer_m))
                 .Or(mang.eq(0).And(dist_to_mang.lt(edge_buffer_m))))
    return labels.updateMask(near_edge.Not())


def sample_labels(cfg, region, feature_image, n_per_class=5000, scale=10, tile_scale=16):
    """Stratified sample of `feature_image` at labelled pixels. Returns ee.FeatureCollection.

    `tile_scale` (1..16) subdivides the server-side computation so large AOIs (Sundarbans,
    Kachchh, ...) do not hit GEE's per-tile limit ("Output of image computation is too large,
    > 80 MiB"). The default tileScale=1 only works for tiny AOIs (Pichavaram); 16 is the safe
    value for wall-to-wall multi-band feature stacks. tileScale does not change the result,
    only how the computation is partitioned.
    """
    import ee  # noqa: F401
    from ..geometry import operational_mask
    lbl = label_image(cfg, region)
    # Restrict labels to the operational AOI (GMW-2020 dilated by buffer_km) so the negative
    # class is drawn from the mangrove halo, matching the masked inference domain (no far-inland
    # negatives the classifier will never be applied to). Positives (GMW) already lie inside.
    aoi = operational_mask(cfg, cfg.raw.get("buffer_km", 2.0))
    stack = feature_image.addBands(lbl).updateMask(aoi)
    return stack.stratifiedSample(
        numPoints=n_per_class, classBand="class", region=region, scale=scale,
        seed=42, geometries=True, dropNulls=True, tileScale=tile_scale)

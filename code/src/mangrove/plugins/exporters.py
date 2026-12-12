"""Default P2 GEE exporters, registered by name.

Each is a thin wrapper that defers the (ee-heavy) ``download.*`` import into the call body, so
importing this module costs nothing until an exporter actually runs. Signature is uniform:
``fn(ee, cfg, manifest, site_key)``. The default ``exporters:`` list in pipeline.yaml selects and
orders these; adding a new export = register a name here and list it in config.
"""
from __future__ import annotations

from ..registry import EXPORTERS


@EXPORTERS.register("s2_s1")
def _s2_s1(ee, cfg, manifest, sk):
    from ..download import satellite
    return satellite.export_s2_s1(ee, cfg, manifest, sk)


@EXPORTERS.register("landsat")
def _landsat(ee, cfg, manifest, sk):
    from ..download import satellite
    return satellite.export_landsat(ee, cfg, manifest, sk)


@EXPORTERS.register("s2_features")
def _s2_features(ee, cfg, manifest, sk):
    from ..download import features_export
    return features_export.export_s2_feature_stacks(ee, cfg, manifest, sk)


@EXPORTERS.register("landsat_features")
def _landsat_features(ee, cfg, manifest, sk):
    from ..download import features_export
    return features_export.export_landsat_feature_stacks(ee, cfg, manifest, sk)


@EXPORTERS.register("gedi")
def _gedi(ee, cfg, manifest, sk):
    from ..download import gedi
    return gedi.export_gedi_table(ee, cfg, manifest, sk)


@EXPORTERS.register("gedi_landsat")
def _gedi_landsat(ee, cfg, manifest, sk):
    from ..download import gedi
    return gedi.export_gedi_landsat_table(ee, cfg, manifest, sk)


@EXPORTERS.register("fabdem")
def _fabdem(ee, cfg, manifest, sk):
    from ..download import ancillary
    return ancillary.export_fabdem(ee, cfg, manifest, sk)


@EXPORTERS.register("viirs")
def _viirs(ee, cfg, manifest, sk):
    from ..download import ancillary
    return ancillary.export_viirs_change(ee, cfg, manifest, sk)


@EXPORTERS.register("palsar")
def _palsar(ee, cfg, manifest, sk):
    from ..download import ancillary
    return ancillary.export_palsar(ee, cfg, manifest, sk)


@EXPORTERS.register("climate_series")
def _climate_series(ee, cfg, manifest, sk):
    from ..download import climate_gee
    return climate_gee.export_climate_series(ee, cfg, manifest, sk)


@EXPORTERS.register("nexgddp")
def _nexgddp(ee, cfg, manifest, sk):
    from ..download import climate_gee
    return climate_gee.export_nexgddp(ee, cfg, manifest, sk)

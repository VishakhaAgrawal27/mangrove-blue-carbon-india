"""Default P3 manual data sources, registered by name.

Uniform signature ``fn(cfg, manifest)``. The ``data_sources:`` list in pipeline.yaml selects and
orders these; adding a manual source = register a name here and list it in config. Imports are
deferred into the call body so importing this module is cheap.
"""
from __future__ import annotations

from ..registry import DATA_SOURCES


@DATA_SOURCES.register("ibtracs")
def _ibtracs(cfg, manifest):
    from ..download.manual import ibtracs
    return ibtracs.run(cfg, manifest)


@DATA_SOURCES.register("maxwell_soc")
def _maxwell_soc(cfg, manifest):
    from ..download.manual import maxwell_soc
    return maxwell_soc.run(cfg, manifest)


@DATA_SOURCES.register("psmsl")
def _psmsl(cfg, manifest):
    from ..download.manual import psmsl
    return psmsl.run(cfg, manifest)


@DATA_SOURCES.register("cmip6_esgf")
def _cmip6_esgf(cfg, manifest):
    from ..download.manual import cmip6_esgf
    return cmip6_esgf.run(cfg, manifest)


@DATA_SOURCES.register("nexgddp_ssp126")
def _nexgddp_ssp126(cfg, manifest):
    from ..download.manual import nexgddp_nccs
    return nexgddp_nccs.run(cfg, manifest)

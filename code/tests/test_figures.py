"""The visualization layer is modular & two-tier: figures self-register in the FIGURES registry, carry a
``scope`` (region | comparison), are driven by config, share one theme, and each returns the files it
produced (or [] when inputs aren't ready)."""
from types import SimpleNamespace

import pytest

from mangrove.registry import FIGURES, load_plugins
from mangrove.config import load_config
from mangrove.state import Manifest


def _fctx(cfg, tmp_path, site=None):
    return SimpleNamespace(cfg=cfg, manifest=Manifest(tmp_path / "m.json"),
                           sites=list(cfg.sites), site=site, out=tmp_path,
                           ranges={"mvi": (0.0, 1.0), "agb": (0.0, 300.0), "carbon": (0.0, 500.0)})


def test_registry_scopes_and_config_resolve():
    load_plugins()
    names = set(FIGURES.names())
    # region + comparison figures both registered, each tagged with a valid scope
    for n in ("region_extent", "region_carbon", "region_mvi", "cmp_extent", "cmp_carbon", "cmp_mvi"):
        assert n in names
        assert getattr(FIGURES[n], "scope", None) in ("region", "comparison")
    assert FIGURES["region_carbon"].scope == "region"
    assert FIGURES["cmp_carbon"].scope == "comparison"
    # every config-listed figure resolves to a registered plugin (no dangling entry)
    cfg = load_config()
    for n in cfg.raw.get("figures", []):
        assert n in names, f"config lists unregistered figure '{n}'"


def test_comparison_gcm_figure_renders(tmp_path):
    pytest.importorskip("matplotlib")
    from mangrove.viz import theme
    theme.apply(); load_plugins()
    cfg = load_config()
    made = FIGURES["cmp_gcm_positioning"](_fctx(cfg, tmp_path))   # GCM constants only, no raster I/O
    assert made and made[0].exists() and made[0].stat().st_size > 1000


def test_region_figures_skip_when_inputs_absent(tmp_path):
    load_plugins()
    cfg = load_config()
    f = _fctx(cfg, tmp_path, site="zzz_no_such_site")    # no outputs for this site -> graceful skip
    assert FIGURES["region_mvi"](f) == []
    assert FIGURES["region_carbon"](f) == []

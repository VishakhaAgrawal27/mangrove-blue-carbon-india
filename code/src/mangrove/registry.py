"""Plugin registries — the extensibility spine.

Adding a data export, a manual data source, or a model becomes a *registration*, not an edit
to the pipeline/runner code:

    from .registry import AGB_MODELS
    @AGB_MODELS.register("my_model")
    class MyAGB: ...

Runners/phases dispatch by a name read from config (``cfg.role("agb")``, ``cfg.exporters`` …),
so swapping or adding an implementation never touches the orchestration. Default implementations
live in ``mangrove.plugins`` and self-register on import (see ``plugins/__init__.py``).

Registries hold *thin wrappers*; the wrappers defer heavy imports (ee / torch / sklearn) into
their call bodies, so importing the plugins package stays cheap regardless of which phase runs.
"""
from __future__ import annotations

from typing import Any

from .errors import ConfigError


class Registry:
    """A name -> implementation map with a friendly error on miss."""

    def __init__(self, kind: str):
        self.kind = kind
        self._m: dict[str, Any] = {}

    def register(self, name: str):
        def deco(obj):
            if name in self._m:
                raise ConfigError(f"duplicate {self.kind} registration '{name}'")
            self._m[name] = obj
            return obj
        return deco

    def __getitem__(self, name: str) -> Any:
        try:
            return self._m[name]
        except KeyError:
            raise ConfigError(
                f"unknown {self.kind} '{name}'",
                hint=f"registered {self.kind}s: {', '.join(sorted(self._m)) or '(none)'} "
                     "— is its plugin module imported in mangrove/plugins/__init__.py?",
            ) from None

    def __contains__(self, name: str) -> bool:
        return name in self._m

    def names(self) -> list[str]:
        return sorted(self._m)


# P2 data exporters:  fn(ee, cfg, manifest, site_key)
EXPORTERS = Registry("exporter")
# P3 manual data sources:  fn(cfg, manifest)
DATA_SOURCES = Registry("data_source")
# Model roles (classes implementing the role interface in plugins/models.py)
EXTENT_MODELS = Registry("extent_model")     # P4 — extent + density
AGB_MODELS = Registry("agb_model")           # P5 + P7 AGB channel
TEMPORAL_MODELS = Registry("temporal_model")  # P7 — temporal projection

# Storage backends ("drivers"):  factory fn(cfg) -> object with push/pull/size/verify/exists/ensure_root
STORAGE = Registry("storage")
# Composable parts INSIDE the science modules — this is what lets a new data source feed a component
# without editing a runner:
VULN_COMPONENTS = Registry("vuln_component")     # P6 MVI: fn(vctx) -> ndarray|None  (a [0,1]-able layer)
TEMPORAL_CHANNELS = Registry("temporal_channel")  # P7 ConvLSTM stack channels (see plugins/channels.py)
CARBON_POOLS = Registry("carbon_pool")           # P5 carbon: fn(agb, soc, ctx) -> ndarray  (Mg C/ha)
BASELINES = Registry("baseline")                 # P7 projection yardsticks: fn(series_THW, years, hz)
FIGURES = Registry("figure")                     # publication figures: fn(fctx) -> list[Path] (see plugins/figures.py)


def load_plugins() -> None:
    """Import the default plugin package so all registrations happen. Idempotent (import cache)."""
    from . import plugins  # noqa: F401

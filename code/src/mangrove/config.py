"""Configuration loading: merges the three YAML files, applies env overrides, and
resolves paths. A single `Config` object is threaded through the whole pipeline.

Env override convention:  MANGROVE_<DOTTED_KEY_UPPER, '.'->'__'>
  e.g.  MANGROVE_GEE__PROJECT=foo        -> cfg.raw['gee']['project']
        MANGROVE_PATHS__SCRATCH_ROOT=/x  -> cfg.raw['paths']['scratch_root']
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError

try:
    import yaml
except ImportError as e:  # pragma: no cover
    raise ConfigError("PyYAML is required", hint="pip install pyyaml") from e

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

# Defaults keep behaviour unchanged when a key is absent from pipeline.yaml (back-compat), and
# document the canonical order. Registries (mangrove.registry) hold the actual implementations.
DEFAULT_EXPORTERS = ["s2_s1", "landsat", "s2_features", "landsat_features", "gedi",
                     "gedi_landsat", "fabdem", "viirs", "palsar", "climate_series", "nexgddp"]
DEFAULT_DATA_SOURCES = ["ibtracs", "maxwell_soc", "psmsl", "cmip6_esgf", "nexgddp_ssp126"]
DEFAULT_ROLES = {"extent": "rf", "agb": "ensemble", "temporal": "convlstm"}
DEFAULT_STORAGE = "rclone"
# composable parts inside the science modules (registry keys; order matters for channels)
DEFAULT_CARBON_POOLS = ["agb", "bgb", "soc"]
DEFAULT_VULN_COMPONENTS = ["climate", "slr", "cyclone", "anthropogenic", "sensitivity"]
DEFAULT_TEMPORAL_CHANNELS = ["agb", "ndvi", "sst_anom", "precip_anom", "slr", "cyclone", "ntl", "elev"]
DEFAULT_BASELINES = ["persistence", "linear_trend"]


@dataclass(frozen=True)
class Site:
    key: str
    name: str
    state: str
    bbox: tuple[float, float, float, float]
    area_km2: float
    root_to_shoot: float
    vlm_mm_per_yr: float
    pool_with: str | None
    country: str = "india"
    carbon_fraction: float | None = None   # OPTIONAL declared species CF, used ONLY in the CF
                                           # sensitivity (module2 meta); primary always uses global 0.47

    @property
    def model_group(self) -> str:
        """Site whose AGB model this site uses (itself unless pooled)."""
        return self.pool_with or self.key


@dataclass
class Config:
    raw: dict[str, Any]
    sites: dict[str, Site]
    datasets: dict[str, Any]
    project_root: Path
    scratch_root: Path
    regions: dict[str, Any] = field(default_factory=dict)

    # ---- convenience accessors ----
    @property
    def gee_project(self) -> str:
        return self.raw["gee"]["project"]

    @property
    def drive_remote(self) -> str:
        return self.raw["drive"]["remote"]

    @property
    def drive_root(self) -> str:
        return self.raw["drive"]["root"]

    def path(self, key: str) -> Path:
        """Resolve a configured path (under paths:) against scratch_root if relative."""
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else (self.scratch_root / p)

    def ensure_dirs(self) -> None:
        for key in ("data", "outputs", "figures", "models", "logs", "reports"):
            self.path(key).mkdir(parents=True, exist_ok=True)

    def site(self, key: str) -> Site:
        try:
            return self.sites[key]
        except KeyError as e:
            raise ConfigError(
                f"Unknown site '{key}'",
                hint=f"valid sites: {', '.join(self.sites)}",
            ) from e

    def model_groups(self) -> dict[str, list[str]]:
        """group_key -> list of member site keys (for pooled AGB models)."""
        groups: dict[str, list[str]] = {}
        for s in self.sites.values():
            groups.setdefault(s.model_group, []).append(s.key)
        return groups

    # ---- extensibility seams (registries + regions) ----
    @property
    def exporters(self) -> list[str]:
        """Ordered P2 exporter names that phase_P2 runs (registry keys)."""
        return list(self.raw.get("exporters") or DEFAULT_EXPORTERS)

    @property
    def data_sources(self) -> list[str]:
        """Ordered P3 manual-source names that phase_P3 runs (registry keys)."""
        return list(self.raw.get("data_sources") or DEFAULT_DATA_SOURCES)

    def role(self, role: str) -> str:
        """Selected implementation name for a model role ('extent'|'agb'|'temporal')."""
        roles = {**DEFAULT_ROLES, **((self.raw.get("model") or {}).get("roles") or {})}
        try:
            return roles[role]
        except KeyError as e:
            raise ConfigError(f"no model role '{role}'",
                              hint=f"defined roles: {', '.join(roles)}") from e

    def region(self, country: str) -> dict[str, Any]:
        """Region attributes for a country (cyclone_basin, tide_gauge_source, …)."""
        return (self.regions.get("countries") or {}).get(country, {})

    def cyclone_basin(self, country: str = "india") -> str:
        """IBTrACS basin code for a country (default NI = North Indian Ocean)."""
        return self.region(country).get("cyclone_basin", "NI")

    # ---- composable-component seams (registry keys) ----
    @property
    def storage(self) -> str:
        return self.raw.get("storage", DEFAULT_STORAGE)

    @property
    def carbon_pools(self) -> list[str]:
        return list(self.raw.get("carbon_pools") or DEFAULT_CARBON_POOLS)

    @property
    def vuln_components(self) -> list[str]:
        return list(self.raw.get("vuln_components") or DEFAULT_VULN_COMPONENTS)

    @property
    def temporal_channels(self) -> list[str]:
        return list(self.raw.get("temporal_channels") or DEFAULT_TEMPORAL_CHANNELS)

    @property
    def baselines(self) -> list[str]:
        return list(self.raw.get("baselines") or DEFAULT_BASELINES)

    def ibtracs_basins(self) -> list[str]:
        """Distinct IBTrACS basins needed across the configured sites' countries."""
        return sorted({self.cyclone_basin(s.country) for s in self.sites.values()})



def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}",
                          hint=f"expected under {_CONFIG_DIR}")
    try:
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"Malformed YAML in {path}: {e}") from e


def _apply_env_overrides(raw: dict) -> dict:
    prefix = "MANGROVE_"
    for env_key, val in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        dotted = env_key[len(prefix):].lower().split("__")
        node = raw
        for part in dotted[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"Env override {env_key} hits a non-dict node")
        # best-effort type coercion
        leaf = dotted[-1]
        node[leaf] = _coerce(val)
    return raw


def _coerce(v: str) -> Any:
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def load_config(config_dir: str | os.PathLike | None = None) -> Config:
    cdir = Path(config_dir) if config_dir else _CONFIG_DIR
    raw = _load_yaml(cdir / "pipeline.yaml")
    raw = _apply_env_overrides(raw)
    sites_raw = _load_yaml(cdir / "sites.yaml")
    datasets = _load_yaml(cdir / "datasets.yaml")
    regions = _load_yaml(cdir / "regions.yaml") if (cdir / "regions.yaml").exists() else {}

    sites: dict[str, Site] = {}
    for key, s in (sites_raw.get("sites") or {}).items():
        try:
            sites[key] = Site(
                key=key,
                name=s["name"],
                state=s["state"],
                bbox=tuple(float(x) for x in s["bbox"]),
                area_km2=float(s["area_km2"]),
                root_to_shoot=float(s["root_to_shoot"]),
                vlm_mm_per_yr=float(s.get("vlm_mm_per_yr", 0.0)),
                pool_with=s.get("pool_with"),
                country=s.get("country", "india"),
                carbon_fraction=(float(s["carbon_fraction"])
                                 if s.get("carbon_fraction") is not None else None),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ConfigError(f"Bad site entry '{key}': {e}") from e
    if not sites:
        raise ConfigError("No sites defined in sites.yaml")

    project_root = Path(__file__).resolve().parents[2]
    scratch_root = Path(raw["paths"]["scratch_root"])
    cfg = Config(raw=raw, sites=sites, datasets=datasets,
                 project_root=project_root, scratch_root=scratch_root, regions=regions)
    return cfg

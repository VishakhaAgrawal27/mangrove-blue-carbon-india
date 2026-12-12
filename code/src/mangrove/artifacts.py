"""Artifact path authority — ONE place that knows every artifact's name and location.

Today the codebase builds artifact names with f-strings scattered across ~8 modules
(``feat_s2_{site}_{year}.tif``, ``outputs/carbon/agb_{site}_{year}.tif`` …). That makes any future
layout change a multi-file hunt and risks drift. This module centralises the knowledge:

    basename(kind, **parts)   -> the file's base name        (e.g. 'feat_s2_coringa_2020.tif')
    remote_rel(kind, **parts) -> path under the Drive root   (e.g. 'feat_s2_coringa_2020.tif')
    local_rel(kind, **parts)  -> path under scratch_root     (e.g. 'data/raw/feat_s2_...tif')

**Back-compatibility is a hard contract:** in the default ``layout='flat'`` every name is
byte-identical to what the code emits today, so the 437 GiB already on Drive and the manifest stay
valid (verified by tests/test_extensibility.py against the literal current names).

``layout='nested'`` is an opt-in that nests *only* regenerable artifacts (outputs/models) under
``{country}/{site}/{category}/…`` for human navigation; **raw inputs are ALWAYS flat** (never
reorganise the irreplaceable exports). Nested mode needs ``cfg`` to resolve a site's country.

Raw exports live flat at the Drive root (matching reality: ``gdrive:mangrove-project/feat_s2_…``);
outputs/models/logs live under those subdirs. ``category`` picks the local base dir via cfg.path().
"""
from __future__ import annotations

from dataclasses import dataclass

# kind -> (category, name_template).  category 'raw' => local under data/raw, remote at Drive root.
# Templates use str.format with the parts passed to the helpers. Scenario/GCM tokens with dots are
# sanitised to '-' by sanitize_parts (matches the exporters' `.replace('.', '-')`); current config
# GCMs have no dots so this is a no-op today. NOTE: the legacy read path in process/climate_assemble
# applies that replace to the WHOLE string incl. the '.csv' extension (a latent bug producing
# '...-csv'); this authority emits the correct '....csv' — reconcile when routing that module.
_KINDS: dict[str, tuple[str, str]] = {
    # ---- raw inputs (ALWAYS flat) ----
    "labels":          ("raw", "labels_{site}.csv"),
    "gedi":            ("raw", "gedi_{site}.csv"),
    "gedi_ls":         ("raw", "gedi_ls_{site}.csv"),
    "feat_s2":         ("raw", "feat_s2_{site}_{year}.tif"),
    "feat_ls":         ("raw", "feat_ls_{site}_{year}.tif"),
    "s2":              ("raw", "s2_{site}_{year}_{season}.tif"),
    "s1":              ("raw", "s1_{site}_{year}_{season}.tif"),
    "landsat":         ("raw", "landsat_{site}_{year}.tif"),
    "palsar":          ("raw", "palsar_{site}_{year}.tif"),
    "fabdem":          ("raw", "fabdem_{site}.tif"),
    "viirs":           ("raw", "viirs_{site}.tif"),
    "climate_era5":    ("raw", "climate_era5_{site}.csv"),
    "climate_oisst":   ("raw", "climate_oisst_{site}.csv"),
    "nexgddp_csv":     ("raw", "nexgddp_{site}_{scenario}_{gcm}.csv"),
    "ibtracs":         ("raw", "ibtracs.{basin}.list.v04r01.csv"),
    # ---- outputs (nestable) ----
    "extent":          ("outputs", "extent/extent_{site}_{year}.tif"),
    "density":         ("outputs", "extent/density_{site}_{year}.tif"),
    "agb":             ("outputs", "carbon/agb_{site}_{year}.tif"),
    "carbon_total":    ("outputs", "carbon/carbon_total_{site}_{year}.tif"),
    "mvi":             ("outputs", "vulnerability/mvi_{site}.tif"),
    "mvi_component":   ("outputs", "vulnerability/mvi_{component}_{site}.tif"),
    "projection":      ("outputs", "projections/agb_proj_{site}_{scenario}_{horizon}.tif"),
    # ---- synthesis / analysis / validation / benchmarking (registered — no ad hoc writes) ----
    "carbon_at_risk":     ("outputs", "synthesis/carbon_at_risk.csv"),
    "scenario_summary":   ("outputs", "synthesis/scenario_summary.csv"),
    "gcm_provenance":     ("outputs", "analysis/gcm_provenance.csv"),
    "gcm_summary":        ("outputs", "analysis/gcm_provenance_summary.json"),
    "temporal_benchmark": ("outputs", "analysis/temporal_benchmark.csv"),
    "cyclone_validation": ("outputs", "analysis/cyclone_validation.csv"),
    # ---- metrics / reports (figures themselves are routed by the viz scope into figures/) ----
    "metrics":            ("outputs", "metrics/{module}_{site}.json"),
    "report":             ("outputs", "reports/{name}.md"),
    # ---- models (nestable) ----
    "extent_model":    ("models", "extent_rf_{site}.pkl"),
    "agb_model":       ("models", "agb_{group}.pkl"),
    "agb_ls_model":    ("models", "agb_ls_{group}.pkl"),
    "convlstm_ckpt":   ("models", "convlstm_{site}.pt"),
    "convlstm_final":  ("models", "convlstm_{site}.final.pt"),
}

def _sanitize(parts: dict) -> dict:
    """Mirror the exporters: scenario/gcm dots -> '-' (no-op for current dot-free GCM names)."""
    out = dict(parts)
    for k in ("scenario", "gcm"):
        if k in out and isinstance(out[k], str):
            out[k] = out[k].replace(".", "-")
    return out


@dataclass(frozen=True)
class Artifact:
    kind: str
    category: str        # 'raw' | 'outputs' | 'models'
    name: str            # base file name (no dirs)
    remote: str          # path under Drive root
    local_rel: str       # path under scratch_root


def _render(kind: str, parts: dict) -> tuple[str, str]:
    try:
        category, tmpl = _KINDS[kind]
    except KeyError:
        raise KeyError(f"unknown artifact kind '{kind}'; known: {', '.join(sorted(_KINDS))}") from None
    try:
        rel = tmpl.format(**_sanitize(parts))
    except KeyError as e:
        raise KeyError(f"artifact '{kind}' missing part {e}") from None
    return category, rel


def resolve(kind: str, *, cfg=None, layout: str = "flat", **parts) -> Artifact:
    """Full resolution. ``layout='nested'`` (cfg required) nests outputs/models under
    {country}/{site}/...; raw is always flat. Default flat == current behaviour."""
    category, rel = _render(kind, parts)
    name = rel.rsplit("/", 1)[-1]

    if category == "raw":
        # Drive: flat at root.  Local: data/raw/<name>.
        return Artifact(kind, category, name, remote=name, local_rel=f"data/raw/{name}")

    # outputs / models
    remote = f"{category}/{rel}"
    local_rel = f"{category}/{rel}"
    if layout == "nested":
        site = parts.get("site")
        if cfg is None or site is None:
            raise ValueError("nested layout needs cfg and a site")
        country = cfg.site(site).country
        sub = f"{country}/{site}/{rel}"
        remote = f"{category}/{sub}"
        local_rel = f"{category}/{sub}"
    return Artifact(kind, category, name, remote=remote, local_rel=local_rel)


def local(kind: str, cfg, *, layout: str = "flat", **parts):
    """Absolute local path under the configured base dir (respects cfg.path() abs-overrides).
    raw -> data/raw/<name>; outputs/models -> cfg.path(category)/<sub>."""
    art = resolve(kind, cfg=cfg, layout=layout, **parts)
    if art.category == "raw":
        return cfg.path("data") / "raw" / art.name
    sub = art.local_rel[len(art.category) + 1:]      # strip leading "<category>/"
    return cfg.path(art.category) / sub


def basename(kind: str, **parts) -> str:
    return resolve(kind, **parts).name


def remote_rel(kind: str, *, cfg=None, layout: str = "flat", **parts) -> str:
    return resolve(kind, cfg=cfg, layout=layout, **parts).remote


def local_rel(kind: str, *, cfg=None, layout: str = "flat", **parts) -> str:
    return resolve(kind, cfg=cfg, layout=layout, **parts).local_rel

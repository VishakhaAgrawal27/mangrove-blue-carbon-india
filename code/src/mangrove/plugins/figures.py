"""Publication figure plugins — TWO tiers, both modular & registered in the FIGURES registry:

  * REGION figures  (`@_region`): one figure PER site, rendered into ``figures/<site>/`` — that region's
    own extent/carbon/MVI/SLR. Signature ``fn(f)`` with ``f.site`` set to the current site.
  * COMPARISON figures (`@_comparison`): one figure across ALL sites, rendered into
    ``figures/comparison/`` — cross-region comparisons/rankings. Signature ``fn(f)`` using ``f.sites``.

Each returns the files it produced (``[]`` if inputs not ready → skip). Adding a figure = write it here +
``@FIGURES.register("name")`` + ``@_region``/``@_comparison``, then list it in ``figures:`` in
pipeline.yaml — no driver edit. ALL styling/scales come from ``viz.theme`` and from ``f.ranges`` (global
per-quantity colour limits the driver precomputes once) so region maps share ONE scale and are directly
comparable. The driver sets ``f.out`` (the target dir) and, for region figures, ``f.site`` per call.
"""
from __future__ import annotations

import numpy as np

from ..registry import FIGURES
from ..viz import theme as T
from ..logging_utils import get_logger

log = get_logger("figures")


def _region(fn):
    fn.scope = "region"; return fn


def _comparison(fn):
    fn.scope = "comparison"; return fn


# ---- raster helpers ----
def _read(path):
    import rasterio
    with rasterio.open(path) as s:
        return s.read(1).astype(float)


def _pixel_ha(path):
    import rasterio
    with rasterio.open(path) as s:
        latc = s.transform.f + s.transform.e * s.height / 2
        m2 = abs(s.transform.a) * 111320 * np.cos(np.radians(latc)) * abs(s.transform.e) * 110540
    return m2 / 1e4


def _vis(ax, path, cmap, vmin, vmax, title):
    a = _read(path)
    im = ax.imshow(np.where(np.isfinite(a) & (a != 0), a, np.nan), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9); ax.axis("off")
    return im


def _extent_area_ha(outputs, sk):
    ys, ar = [], []
    for p in sorted((outputs / "extent").glob(f"extent_{sk}_*.tif")):
        try:
            a = _read(p)
            if np.any(a > 0):
                ys.append(int(p.stem.split("_")[-1])); ar.append(float(np.nansum(a > 0)) * _pixel_ha(p))
        except Exception:  # noqa: BLE001
            continue
    return ys, ar


# =====================================================================================
# REGION figures (one per site, into figures/<site>/)
# =====================================================================================
@FIGURES.register("region_extent")
@_region
def region_extent(f):
    import matplotlib.pyplot as plt
    out = f.cfg.path("outputs"); yr = f.cfg.raw["time"]["s2_end"]
    ys, ar = _extent_area_ha(out, f.site)
    dens = out / "extent" / f"density_{f.site}_{yr}.tif"
    if not ys and not dens.exists():
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    if ys:
        a1.plot(ys, ar, marker="o", ms=4, color=T.site_color(f.site))
        a1.set_xlabel(T.LABEL["year"]); a1.set_ylabel(T.LABEL["extent_ha"]); a1.set_title("Extent trend")
    else:
        a1.axis("off")
    if dens.exists():
        im = _vis(a2, dens, T.CMAP["density"], 0, None, f"Density ({yr})")
        fig.colorbar(im, ax=a2, shrink=0.7)
    else:
        a2.axis("off")
    fig.suptitle(f"O1 · {T.site_label(f.site)} — mangrove extent & density", fontweight="bold")
    return [T.save(fig, f.out / "region_extent.png")]


@FIGURES.register("region_carbon")
@_region
def region_carbon(f):
    import matplotlib.pyplot as plt
    out = f.cfg.path("outputs"); yr = f.cfg.raw["time"]["s2_end"]
    agb = out / "carbon" / f"agb_{f.site}_{yr}.tif"
    car = out / "carbon" / f"carbon_total_{f.site}_{yr}.tif"
    if not (agb.exists() or car.exists()):
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    if agb.exists():
        im = _vis(a1, agb, T.CMAP["agb"], *f.ranges.get("agb", (0, None)), f"AGB ({yr})")
        fig.colorbar(im, ax=a1, shrink=0.7, label=T.LABEL["agb"])
    else:
        a1.axis("off")
    if car.exists():
        im = _vis(a2, car, T.CMAP["carbon"], *f.ranges.get("carbon", (0, None)), f"Total carbon ({yr})")
        fig.colorbar(im, ax=a2, shrink=0.7, label=T.LABEL["carbon"])
    else:
        a2.axis("off")
    fig.suptitle(f"O2 · {T.site_label(f.site)} — AGB & total ecosystem carbon", fontweight="bold")
    return [T.save(fig, f.out / "region_carbon.png")]


@FIGURES.register("region_mvi")
@_region
def region_mvi(f):
    import matplotlib.pyplot as plt
    out = f.cfg.path("outputs") / "vulnerability"
    mvi = out / f"mvi_{f.site}.tif"
    comps = [(c, out / f"mvi_{c}_{f.site}.tif") for c in f.cfg.vuln_components]
    comps = [(c, p) for c, p in comps if p.exists()]
    if not mvi.exists():
        return []
    panels = [("MVI", mvi)] + [(T.COMP_LABEL.get(c, c), p) for c, p in comps]
    n = len(panels); cols = 3; rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for (ttl, p), ax in zip(panels, axes.ravel()):
        im = _vis(ax, p, T.CMAP["mvi"], 0, 1, ttl)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5, label=T.LABEL["mvi"])
    fig.suptitle(f"O3 · {T.site_label(f.site)} — MVI & components (cross-site weights)", fontweight="bold")
    return [T.save(fig, f.out / "region_mvi.png")]


@FIGURES.register("region_slr")
@_region
def region_slr(f):
    try:
        from ..process.climate_assemble import future_climate
        data = f.cfg.path("data") / "raw"
        fig, ax = T.new_fig(7, 4.5); drew = False
        for scen in f.cfg.raw["scenarios"]:
            first = True
            for gcm in f.cfg.raw["gcms"]:
                fut = future_climate(f.cfg, f.site, data, scen, gcm, None)
                if "slr_rel" in getattr(fut, "columns", []):
                    s = fut["slr_rel"].dropna(); s = s[(s.index >= 2020) & (s.index <= 2050)]
                    if len(s):
                        ax.plot(s.index, s.values, lw=0.8, alpha=0.55, color=T.site_color(scen),
                                label=T.SCENARIO_LABEL.get(scen, scen) if first else None)
                        first = False; drew = True
        if not drew:
            import matplotlib.pyplot as plt; plt.close(fig); return []
        ax.set_xlabel(T.LABEL["year"]); ax.set_ylabel(T.LABEL["slr"]); ax.legend()
        ax.set_title(f"{T.site_label(f.site)} — relative sea-level rise (CMIP6, baseline-anchored + VLM)")
        return [T.save(fig, f.out / "region_slr.png")]
    except Exception as e:  # noqa: BLE001
        log.warning("region_slr %s skipped: %s", f.site, e); return []


# =====================================================================================
# COMPARISON figures (across all sites, into figures/comparison/)
# =====================================================================================
@FIGURES.register("cmp_extent")
@_comparison
def cmp_extent(f):
    out = f.cfg.path("outputs")
    rows = {sk: _extent_area_ha(out, sk) for sk in f.sites}
    rows = {sk: v for sk, v in rows.items() if v[0]}
    if not rows:
        return []
    fig, ax = T.new_fig(8, 5)
    for sk, (ys, ar) in sorted(rows.items()):
        ax.plot(ys, ar, marker="o", ms=4, color=T.site_color(sk), label=T.site_label(sk))
    ax.set_xlabel(T.LABEL["year"]); ax.set_ylabel(T.LABEL["extent_ha"])
    ax.set_title("O1 · Mangrove extent by region (comparison)"); ax.legend(ncol=2)
    return [T.save(fig, f.out / "cmp_extent_timeseries.png")]


@FIGURES.register("cmp_carbon")
@_comparison
def cmp_carbon(f):
    out = f.cfg.path("outputs"); yr = f.cfg.raw["time"]["s2_end"]
    tot = {}
    for sk in f.sites:
        p = out / "carbon" / f"carbon_total_{sk}_{yr}.tif"
        if p.exists():
            v = _read(p); v = v[np.isfinite(v) & (v > 0)]
            if v.size:
                tot[sk] = float(np.mean(v))
    if not tot:
        return []
    fig, ax = T.new_fig(8, 4.5)
    ks = sorted(tot, key=lambda k: -tot[k])
    ax.bar([T.site_label(k) for k in ks], [tot[k] for k in ks], color=[T.site_color(k) for k in ks])
    ax.set_ylabel(T.LABEL["carbon"]); ax.set_title("O2 · Mean total carbon density by region (comparison)")
    for t in ax.get_xticklabels():
        t.set_rotation(30); t.set_ha("right")
    return [T.save(fig, f.out / "cmp_carbon_by_region.png")]


@FIGURES.register("cmp_mvi")
@_comparison
def cmp_mvi(f):
    import matplotlib.pyplot as plt
    out = f.cfg.path("outputs") / "vulnerability"
    means = {}; ws = None
    for sk in f.sites:
        p = out / f"mvi_{sk}.tif"
        if p.exists():
            v = _read(p); v = v[np.isfinite(v) & (v > 0)]
            if v.size:
                means[sk] = float(np.mean(v))
        e = f.manifest.get(f"P6.mvi.{sk}")
        if ws is None and e and isinstance(e.get("meta"), dict):
            ws = e["meta"].get("weight_sensitivity")
    saved = []
    if means:
        fig, ax = T.new_fig(8, 4.5)
        ks = sorted(means, key=lambda k: -means[k])
        ax.bar([T.site_label(k) for k in ks], [means[k] for k in ks], color=[T.site_color(k) for k in ks])
        ax.set_ylabel(T.LABEL["mvi"]); ax.set_title("O3 · Mean MVI by region — vulnerability ranking")
        for t in ax.get_xticklabels():
            t.set_rotation(30); t.set_ha("right")
        saved.append(T.save(fig, f.out / "cmp_mvi_ranking.png"))
    if ws:
        comps = list(next(iter(ws.values())).keys())
        fig, ax = T.new_fig(8, 4.5); x = np.arange(len(comps)); w = 0.27
        for i, (m, wd) in enumerate(ws.items()):
            ax.bar(x + (i - 1) * w, [wd[c] for c in comps], w, label=m)
        ax.set_xticks(x); ax.set_xticklabels([T.COMP_LABEL.get(c, c) for c in comps], rotation=20, ha="right")
        ax.set_ylabel("Component weight"); ax.legend()
        ax.set_title("O3 · Cross-site MVI weights (entropy primary; equal/PCA sensitivity)")
        saved.append(T.save(fig, f.out / "cmp_mvi_weights.png"))
    return saved


@FIGURES.register("cmp_gcm_positioning")
@_comparison
def cmp_gcm(f):
    try:
        from ..analysis.gcm_provenance import positioning_table, positioning_summary
        from ..viz.figures import gcm_sensitivity_figure
        df = positioning_table(f.cfg.raw.get("gcms")); s = positioning_summary(f.cfg.raw.get("gcms"))
        return [gcm_sensitivity_figure(df, f.out / "cmp_gcm_ecs_tcr.png", s)]
    except Exception as e:  # noqa: BLE001
        log.warning("cmp_gcm skipped: %s", e); return []


@FIGURES.register("cmp_carbon_at_risk")
@_comparison
def cmp_carbon_at_risk(f):
    from .. import artifacts as A
    p = A.local("carbon_at_risk", f.cfg)
    if not p.exists():
        return []
    import pandas as pd
    from ..viz.figures import carbon_at_risk_bar
    df = pd.read_csv(p); out = []
    for (scen, yr), _ in df.groupby(["scenario", "year"]):
        out.append(carbon_at_risk_bar(df, f.out / f"cmp_carbon_at_risk_{scen}_{int(yr)}.png", scen, int(yr)))
    return out

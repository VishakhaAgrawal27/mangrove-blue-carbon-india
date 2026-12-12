#!/usr/bin/env python
"""Publication figures for the validated O4 (ensemble SDM) / O5 (carbon-at-risk) pivot.

Reads the JSON summaries (outputs/sdm/*.json) and the raster deliverables
(outputs/projections_sdm/*.tif) and writes PNG/PDF figures to outputs/figures/o4o5/.

Figures
  fig1_validation        : per-site ensemble skill (AUC, TSS, Boyce) + per-algorithm AUC heatmap
  fig2_carbon_at_risk    : carbon-at-risk MtC by site x scenario (grouped bars) + fraction-of-stock
  fig3_suitability_maps  : per-site current suitability (decimated read), 2x3 panel
  fig4_loss_maps         : per-site drowned mask under ssp585_2100 over suitability, 2x3 panel
  fig5_mvi_reweight      : MVI weighting-scheme AUC + component weights (O3 honesty panel)

  python scripts/figures_o4o5.py
"""
from __future__ import annotations
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import rasterio
from rasterio.enums import Resampling

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SDM = ROOT / "outputs/sdm"
RAS = ROOT / "outputs/projections_sdm"
OUT = ROOT / "outputs/figures/o4o5"
OUT.mkdir(parents=True, exist_ok=True)

# site order = descending carbon stock (matches carbon_at_risk.json ordering intent)
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
SSPS = ["ssp126_2050", "ssp245_2050", "ssp585_2050", "ssp585_2100"]
SSP_LBL = {"ssp126_2050": "SSP1-2.6 2050", "ssp245_2050": "SSP2-4.5 2050",
           "ssp585_2050": "SSP5-8.5 2050", "ssp585_2100": "SSP5-8.5 2100"}
MAXDIM = 1400  # decimated raster read cap


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf")


def _read_decimated(path):
    with rasterio.open(path) as d:
        H, W = d.height, d.width
        f = max(1, int(np.ceil(max(H, W) / MAXDIM)))
        oh, ow = max(1, H // f), max(1, W // f)
        a = d.read(1, out_shape=(oh, ow), resampling=Resampling.average).astype("float32")
        nd = d.nodata
    if nd is not None:
        a = np.where(a == nd, np.nan, a)
    return a


def fig1_validation():
    rows = []
    for s in SITES:
        p = SDM / f"sdm_pivot_{s}.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        rows.append((s, j))
    sites = [r[0] for r in rows]
    ens_auc = [r[1]["ensemble"]["auc"] for r in rows]
    ens_tss = [r[1]["ensemble"]["tss"] for r in rows]
    ens_boyce = [r[1]["ensemble"]["boyce"] for r in rows]

    fig, (axb, axh) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(sites)); w = 0.26
    axb.bar(x - w, ens_auc, w, label="AUC", color="#2c7fb8")
    axb.bar(x, ens_tss, w, label="TSS", color="#7fcdbb")
    axb.bar(x + w, ens_boyce, w, label="Boyce", color="#fec44f")
    axb.axhline(0.7, ls="--", c="grey", lw=1)
    axb.text(len(sites) - 0.5, 0.71, "AUC=0.7 inclusion", fontsize=8, c="grey", ha="right")
    axb.set_xticks(x); axb.set_xticklabels(sites, rotation=30, ha="right")
    axb.set_ylim(0, 1.05); axb.set_ylabel("score"); axb.legend(loc="lower right", fontsize=9)
    axb.set_title("O4 ensemble SDM skill (5-fold spatial-block CV)")

    algos = ["RF", "ExtraTrees", "GBM", "GLM", "GAM", "MaxEnt"]
    M = np.full((len(sites), len(algos)), np.nan)
    for i, (s, j) in enumerate(rows):
        for k, a in enumerate(algos):
            if a in j["members"]:
                M[i, k] = j["members"][a]["auc"]
    im = axh.imshow(M, cmap="viridis", vmin=0.7, vmax=1.0, aspect="auto")
    axh.set_xticks(range(len(algos))); axh.set_xticklabels(algos, rotation=30, ha="right")
    axh.set_yticks(range(len(sites))); axh.set_yticklabels(sites)
    for i in range(len(sites)):
        for k in range(len(algos)):
            if np.isfinite(M[i, k]):
                axh.text(k, i, f"{M[i,k]:.2f}", ha="center", va="center", fontsize=7,
                         color="white" if M[i, k] < 0.88 else "black")
    axh.set_title("per-algorithm AUC")
    fig.colorbar(im, ax=axh, fraction=0.046, pad=0.04, label="AUC")
    fig.suptitle("Figure 1 — O4 species-distribution-model validation", fontweight="bold")
    _save(fig, "fig1_validation")


def _raster_car_totals():
    """Authoritative O5: sum carbon-at-risk rasters (full-grid, InVEST-style) -> MtC per site x ssp.
    These supersede the subsample carbon_at_risk.json (see PIVOT_IMPLEMENTATION_LOG.md)."""
    car = {}
    stock = {d["site"]: d for d in json.loads((SDM / "carbon_at_risk.json").read_text())}
    for s in SITES:
        sp = RAS / f"suit_current_{s}.tif"
        if not sp.exists():
            continue
        with rasterio.open(sp) as d:
            t = d.transform
        px_ha = (abs(t.a) * 111320) * (abs(t.e) * 111320) / 1e4
        rec = {"carbon_stock_MtC": stock.get(s, {}).get("carbon_stock_MtC", np.nan)}
        for ssp in SSPS:
            rp = RAS / f"carbon_at_risk_{s}_{ssp}.tif"
            if not rp.exists():
                rec[ssp] = np.nan; continue
            with rasterio.open(rp) as d:
                a = d.read(1).astype("float64")
                nd = d.nodata
            if nd is not None:
                a = np.where(a == nd, 0.0, a)
            rec[ssp] = float(np.nansum(a) * px_ha / 1e6)
        car[s] = rec
    return car


def fig2_carbon_at_risk():
    car = _raster_car_totals()
    sites = [s for s in SITES if s in car]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(sites)); w = 0.2
    colors = ["#9ecae1", "#6baed6", "#fb6a4a", "#a50f15"]
    for k, ssp in enumerate(SSPS):
        vals = [car[s][ssp] for s in sites]
        a1.bar(x + (k - 1.5) * w, vals, w, label=SSP_LBL[ssp], color=colors[k])
    a1.set_xticks(x); a1.set_xticklabels(sites, rotation=30, ha="right")
    a1.set_ylabel("carbon at risk (MtC)"); a1.legend(fontsize=8)
    a1.set_title("O5 carbon at risk (absolute, MtC)")

    for k, ssp in enumerate(SSPS):
        frac = [100 * car[s][ssp] / car[s]["carbon_stock_MtC"] for s in sites]
        a2.bar(x + (k - 1.5) * w, frac, w, label=SSP_LBL[ssp], color=colors[k])
    a2.set_xticks(x); a2.set_xticklabels(sites, rotation=30, ha="right")
    a2.set_ylabel("% of present stock at risk"); a2.legend(fontsize=8)
    a2.set_title("O5 carbon at risk (fraction of stock)")

    tot = {ssp: sum(car[s][ssp] for s in sites) for ssp in SSPS}
    sub = " | ".join(f"{SSP_LBL[s]}: {tot[s]:.2f} MtC" for s in SSPS)
    fig.suptitle(f"Figure 2 — O5 carbon at risk   (national totals: {sub})", fontweight="bold", fontsize=11)
    _save(fig, "fig2_carbon_at_risk")


def fig3_suitability_maps():
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for ax, s in zip(axs.ravel(), SITES):
        p = RAS / f"suit_current_{s}.tif"
        if not p.exists():
            ax.set_visible(False); continue
        a = _read_decimated(p)
        im = ax.imshow(a, cmap="YlGn", vmin=0, vmax=1)
        ax.set_title(s); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Figure 3 — O4 present mangrove occurrence probability (ensemble SDM)",
                 fontweight="bold")
    _save(fig, "fig3_suitability_maps")


def fig4_loss_maps():
    ssp = "ssp585_2100"
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    lcmap = ListedColormap(["#d73027"])
    for ax, s in zip(axs.ravel(), SITES):
        sp = RAS / f"suit_current_{s}.tif"; lp = RAS / f"loss_{s}_{ssp}.tif"
        if not (sp.exists() and lp.exists()):
            ax.set_visible(False); continue
        suit = _read_decimated(sp)
        loss = _read_decimated(lp)
        ax.imshow(suit, cmap="Greys", vmin=0, vmax=1.6)  # muted backdrop
        lm = np.where(loss > 0.05, 1.0, np.nan)
        ax.imshow(lm, cmap=lcmap, vmin=0, vmax=1)
        ax.set_title(s); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Figure 4 — O4 drowned mangrove under {SSP_LBL[ssp]} (red) over present suitability",
                 fontweight="bold")
    _save(fig, "fig4_loss_maps")


def fig5_mvi_reweight():
    j = json.loads((SDM / "mvi_reweight.json").read_text())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    schemes = ["entropy", "pca", "supervised"]
    aucs = [j["auc"][s] for s in schemes]
    bars = a1.bar(schemes, aucs, color=["#bdbdbd", "#969696", "#3182bd"])
    a1.axhline(0.5, ls="--", c="red", lw=1); a1.text(2.4, 0.51, "no skill", c="red", fontsize=8, ha="right")
    a1.set_ylim(0, 0.75); a1.set_ylabel("AUC vs observed extent loss")
    a1.set_title("O3 MVI weighting skill")
    for b, v in zip(bars, aucs):
        a1.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)

    comps = ["climate", "slr", "cyclone", "anthropogenic", "sensitivity"]
    wkeys = {"entropy": "entropy", "pca": "pca", "supervised": "supervised_stdcoef"}
    x = np.arange(len(comps)); w = 0.26
    for k, s in enumerate(schemes):
        vals = [j["weights"][wkeys[s]][c] for c in comps]
        a2.bar(x + (k - 1) * w, vals, w, label=s)
    a2.axhline(0, c="k", lw=0.6)
    a2.set_xticks(x); a2.set_xticklabels(comps, rotation=30, ha="right")
    a2.set_ylabel("weight / std. coef"); a2.legend(fontsize=8)
    a2.set_title("MVI component weights by scheme")
    fig.suptitle("Figure 5 — O3 MVI validation (entropy has no skill; SLR-vulnerability reframe)",
                 fontweight="bold")
    _save(fig, "fig5_mvi_reweight")


def main():
    print("building O4/O5 figures ->", OUT)
    fig1_validation()
    fig2_carbon_at_risk()
    fig3_suitability_maps()
    fig4_loss_maps()
    fig5_mvi_reweight()
    print("done")


if __name__ == "__main__":
    main()

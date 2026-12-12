#!/usr/bin/env python
"""Figures for the Tier1+2 recommendation outcomes (O3 rebuild, O5 decomposition, O4 bounds).
Reads outputs/sdm/{mvi_longwindow,o4o5_bounds,mvi_rebuild}.json + the rebuilt MVI rasters.
Writes outputs/figures/recs/figR{1..4}.{png,pdf}.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SDM = ROOT / "outputs/sdm"; VUL = ROOT / "outputs/vulnerability"
OUT = ROOT / "outputs/figures/recs"; OUT.mkdir(parents=True, exist_ok=True)
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
SSPS = ["ssp126_2050", "ssp245_2050", "ssp585_2050", "ssp585_2100"]
SLBL = {"ssp126_2050": "SSP1-2.6\n2050", "ssp245_2050": "SSP2-4.5\n2050",
        "ssp585_2050": "SSP5-8.5\n2050", "ssp585_2100": "SSP5-8.5\n2100"}


def _save(fig, n):
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"{n}.{e}", dpi=160, bbox_inches="tight")
    plt.close(fig); print("wrote", n)


def figR1_o3_validation():
    lw = json.loads((SDM / "mvi_longwindow.json").read_text())
    rb = json.loads((SDM / "mvi_rebuild.json").read_text())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    schemes = ["equal", "entropy", "pca", "supervised_cv"]
    aucs = [lw["auc"][s] for s in schemes]
    cols = ["#2c7fb8", "#bdbdbd", "#969696", "#41ab5d"]
    b = a1.bar(["equal\n(PRIMARY)", "entropy\n(old)", "PCA", "supervised\n(CV)"], aucs, color=cols)
    a1.axhline(0.5, ls="--", c="red", lw=1); a1.text(3.3, 0.515, "no skill", c="red", fontsize=8, ha="right")
    a1.axhline(0.49, ls=":", c="darkred", lw=1.2); a1.text(0, 0.45, "short-window (2018-25) AUC 0.49", c="darkred", fontsize=8)
    a1.set_ylim(0, 0.85); a1.set_ylabel("AUC vs observed 1996→2020 GMW loss")
    a1.set_title("O3 long-window validation (5 sites, spatial-block CV)")
    for bi, v in zip(b, aucs): a1.text(bi.get_x()+bi.get_width()/2, v+0.01, f"{v:.3f}", ha="center", fontsize=9)
    comps = ["climate", "slr", "cyclone", "anthropogenic", "sensitivity"]
    w = [rb["weights"]["supervised_stdcoef"][c] for c in comps]
    a2.barh(comps[::-1], w[::-1], color="#41ab5d")
    a2.axvline(0, c="k", lw=0.6); a2.set_xlabel("supervised std. coefficient (all positive = sensible)")
    a2.set_title("Validated supervised MVI weights")
    fig.suptitle("Figure R1 — O3 vulnerability index VALIDATED over 24 years (AUC 0.71)", fontweight="bold")
    _save(fig, "figR1_o3_validation")


def figR2_o5_decomp():
    j = json.loads((SDM / "o4o5_bounds.json").read_text())
    bio = [sum(j["sites"][s]["scenarios"][ssp]["noaccr"]["biomass_at_risk_MtC"] for s in j["sites"]) for ssp in SSPS]
    soc = [sum(j["sites"][s]["scenarios"][ssp]["noaccr"]["soc_at_risk_MtC"] for s in j["sites"]) for ssp in SSPS]
    fig, ax = plt.subplots(figsize=(8, 5.2)); x = np.arange(len(SSPS))
    ax.bar(x, bio, 0.6, label="biomass at risk (prompt, ~certain)", color="#d95f0e")
    ax.bar(x, soc, 0.6, bottom=bio, label="SOC at risk (may persist after drowning)", color="#8c6bb1")
    for i in range(len(SSPS)):
        tot = bio[i]+soc[i]
        ax.text(i, tot+0.15, f"{tot:.1f}\n({100*bio[i]/tot:.0f}% bio)", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([SLBL[s] for s in SSPS]); ax.set_ylabel("carbon at risk (MtC, no-accretion)")
    ax.legend(); ax.set_title("Figure R2 — O5: at-risk carbon is ~94% SOIL carbon (biomass loss small)", fontweight="bold")
    _save(fig, "figR2_o5_decomposition")


def figR3_o4_bounds():
    j = json.loads((SDM / "o4o5_bounds.json").read_text()); nat = j["national_MtC_range"]
    fig, ax = plt.subplots(figsize=(8, 5.2)); x = np.arange(len(SSPS))
    lo = [nat[s]["accr"] for s in SSPS]; hi = [nat[s]["noaccr"] for s in SSPS]
    ax.bar(x-0.2, lo, 0.4, label="accretion (Schuerch, lower loss)", color="#74add1")
    ax.bar(x+0.2, hi, 0.4, label="no-accretion (Saintilan, upper loss)", color="#d73027")
    for i in range(len(SSPS)):
        ax.text(x[i]-0.2, lo[i]+0.1, f"{lo[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i]+0.2, hi[i]+0.1, f"{hi[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([SLBL[s] for s in SSPS]); ax.set_ylabel("national carbon at risk (MtC)")
    ax.legend(); ax.set_title("Figure R3 — O4: carbon-at-risk BOUNDED (accretion ↔ no-accretion)", fontweight="bold")
    _save(fig, "figR3_o4_bounds")


def figR4_mvi_maps():
    fig, axs = plt.subplots(2, 6, figsize=(20, 7))
    for j, s in enumerate(SITES):
        for i, kind in enumerate(["equal", "supervised"]):
            ax = axs[i, j]; p = VUL / f"mvi_{kind}_{s}.tif"
            if not p.exists(): ax.set_visible(False); continue
            with rasterio.open(p) as d:
                f = max(1, int(np.ceil(max(d.height, d.width)/700)))
                a = d.read(1, out_shape=(max(1, d.height//f), max(1, d.width//f)), resampling=Resampling.average)
            im = ax.imshow(a, cmap="YlOrRd", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
            if i == 0: ax.set_title(s, fontsize=10)
            if j == 0: ax.set_ylabel(f"MVI\n{kind}", fontsize=10)
    fig.suptitle("Figure R4 — rebuilt MVI rasters: equal-weight (top) vs supervised (bottom)", fontweight="bold")
    fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01, label="vulnerability")
    _save(fig, "figR4_mvi_maps")


def main():
    figR1_o3_validation(); figR2_o5_decomp(); figR3_o4_bounds(); figR4_mvi_maps()
    print("done ->", OUT)


if __name__ == "__main__":
    raise SystemExit(main())

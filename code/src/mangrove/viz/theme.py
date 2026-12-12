"""Shared publication design language for ALL figures — one place that defines style, colour, scales,
labels and units so every figure (registered in plugins/figures.py) is visually consistent and
journal-ready. Import `theme` from any figure plugin; never set rcParams/colours ad hoc in a figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---- consistent rcParams (apply() called once by the driver) ----
RC = {
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.fontsize": 8, "legend.frameon": False, "figure.constrained_layout.use": True,
}

# Stable, colour-blind-friendly per-site colours (order = the 7 study sites W->E).
_SITE_ORDER = ["sundarbans", "bhitarkanika", "krishna", "coringa", "kachchh", "muthupet", "pichavaram"]
_OKABE_ITO = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#999999"]

# Consistent colormaps + axis labels/units used across figures (single source of truth).
CMAP = {"extent": "Greens", "density": "YlGn", "agb": "viridis", "carbon": "YlOrBr",
        "mvi": "magma_r", "anomaly": "RdBu_r"}
LABEL = {"agb": "AGB (Mg ha$^{-1}$)", "carbon": "Total carbon (Mg C ha$^{-1}$)",
         "extent_ha": "Mangrove extent (ha)", "mvi": "Vulnerability index (0–1)",
         "slr": "Relative SLR rise (m)", "year": "Year"}
# Display names for the 5 MVI components + 3 SSP scenarios (consistent terminology everywhere).
COMP_LABEL = {"climate": "Climate", "slr": "Sea-level rise", "cyclone": "Cyclone",
              "anthropogenic": "Anthropogenic", "sensitivity": "Eco-sensitivity"}
SCENARIO_LABEL = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}


def apply():
    plt.rcParams.update(RC)


def site_color(site: str) -> str:
    try:
        return _OKABE_ITO[_SITE_ORDER.index(site) % len(_OKABE_ITO)]
    except ValueError:
        return _OKABE_ITO[hash(site) % len(_OKABE_ITO)]


def site_label(site: str) -> str:
    return site.replace("_", " ").title()


def new_fig(w=7.0, h=4.5):
    return plt.subplots(figsize=(w, h))


def save(fig, path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path

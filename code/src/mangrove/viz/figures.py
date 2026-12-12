"""Publication figures + quick-look maps. Uses a headless backend so it runs under sbatch."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..logging_utils import get_logger  # noqa: E402

log = get_logger("viz")


def save_map(array2d: np.ndarray, out_path: str | Path, title: str = "",
             cmap: str = "viridis", vmin=None, vmax=None, cbar_label: str = ""):
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(np.asarray(array2d, float), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title); ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    log.info("saved figure %s", out_path)
    return out_path


def carbon_at_risk_bar(risk_df, out_path: str | Path, scenario: str, year: int):
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    d = risk_df[(risk_df["scenario"] == scenario) & (risk_df["year"] == year)]
    d = d.sort_values("delta_c", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(d["site"], d["delta_c"])
    ax.set_ylabel("Carbon at risk ΔC (Mg C)")
    ax.set_title(f"Carbon-at-risk by site — {scenario} {year}")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def gcm_sensitivity_figure(df, out_path: str | Path, summary: dict | None = None):
    """Plot the chosen GCMs' ECS vs TCR against the full CMIP6 ranges — shows the subset brackets
    (rather than clusters within) the CMIP6 sensitivity distribution. df: positioning_table output."""
    from ..analysis.gcm_provenance import (CMIP6_ECS_MIN, CMIP6_ECS_MAX,
                                           CMIP6_TCR_MIN, CMIP6_TCR_MAX, AR6_ECS_BEST)
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    # full CMIP6 ECS x TCR envelope + AR6 best-estimate line
    ax.axvspan(CMIP6_ECS_MIN, CMIP6_ECS_MAX, color="0.92", label="CMIP6 ECS range")
    ax.axhspan(CMIP6_TCR_MIN, CMIP6_TCR_MAX, color="0.96", zorder=0)
    ax.axvline(AR6_ECS_BEST, color="0.5", ls="--", lw=1, label="AR6 ECS best (3.0 K)")
    ax.scatter(df["ecs_K"], df["tcr_K"], s=60, c="tab:blue", zorder=3)
    for _, r in df.iterrows():
        ax.annotate(r["gcm"], (r["ecs_K"], r["tcr_K"]), xytext=(5, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Equilibrium climate sensitivity ECS (K)")
    ax.set_ylabel("Transient climate response TCR (K)")
    ax.set_xlim(CMIP6_ECS_MIN - 0.2, CMIP6_ECS_MAX + 0.2)
    title = "5-GCM subset vs CMIP6 sensitivity distribution"
    if summary and summary.get("subset_ecs_mean") is not None:
        title += f"\nsubset mean ECS {summary['subset_ecs_mean']} K · covers {int(100*summary['ecs_span_covered_frac'])}% of CMIP6 ECS span"
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    log.info("saved figure %s", out_path)
    return out_path


def cv_scatter(y_true, y_pred, out_path: str | Path, title: str = "AGB CV"):
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.4)
    lim = [0, np.nanpercentile(np.concatenate([y_true, y_pred]), 99)]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("Observed AGB (Mg/ha)"); ax.set_ylabel("Predicted AGB (Mg/ha)")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path

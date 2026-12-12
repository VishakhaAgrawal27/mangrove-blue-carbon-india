#!/usr/bin/env python
"""Generate the publication figure set — a THIN, scope-aware driver over the FIGURES registry.

Figures are modular plugins (mangrove/plugins/figures.py) with a ``scope``:
  * ``region``     → rendered once PER site into ``figures/<site>/``  (that region's own results)
  * ``comparison`` → rendered once across ALL sites into ``figures/comparison/``

This driver only: resolves which figures to make (cfg.figures, or all registered), precomputes the
GLOBAL colour limits per quantity (so every region map shares one scale and is directly comparable),
builds the per-call context, dispatches by scope, and optionally pushes to Drive. Add/rename a figure =
register it + list it in pipeline.yaml — never edit here.

  python scripts/make_figures.py                          # cfg.figures, all sites
  python scripts/make_figures.py --sites coringa          # region figures for one site + comparisons
  python scripts/make_figures.py --only region_mvi --push
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove.config import load_config                          # noqa: E402
from mangrove.state import Manifest                              # noqa: E402
from mangrove.logging_utils import setup_logging, get_logger     # noqa: E402
from mangrove.registry import FIGURES, load_plugins              # noqa: E402
from mangrove.viz import theme                                   # noqa: E402

log = get_logger("make_figures")


def _global_ranges(cfg, sites):
    """GLOBAL (across-site) 2–98th-percentile colour limits per quantity, so region maps are comparable."""
    import rasterio
    yr = cfg.raw["time"]["s2_end"]; out = cfg.path("outputs")
    spec = {"agb": ("carbon", f"agb_{{}}_{yr}.tif"), "carbon": ("carbon", f"carbon_total_{{}}_{yr}.tif")}
    ranges = {"mvi": (0.0, 1.0)}
    for q, (sub, pat) in spec.items():
        vals = []
        for sk in sites:
            p = out / sub / pat.format(sk)
            if p.exists():
                with rasterio.open(p) as s:
                    a = s.read(1).astype(float)
                v = a[np.isfinite(a) & (a > 0)]
                if v.size:
                    vals.append(v[:: max(1, v.size // 50000)])          # subsample for speed
        if vals:
            allv = np.concatenate(vals)
            ranges[q] = (float(np.percentile(allv, 2)), float(np.percentile(allv, 98)))
    return ranges


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", default=None)
    ap.add_argument("--only", nargs="+", default=None, help="generate only these registered figures")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--push", action="store_true", help="push figures/ tree to Drive")
    args = ap.parse_args(argv)

    cfg = load_config(args.config_dir); cfg.ensure_dirs()
    setup_logging(cfg.path("logs"), run_name="make_figures")
    load_plugins(); theme.apply()
    manifest = Manifest(cfg.path("data") / "manifest.json")
    sites = args.sites or list(cfg.sites)
    figroot = cfg.path("outputs") / "figures"; figroot.mkdir(parents=True, exist_ok=True)
    ranges = _global_ranges(cfg, list(cfg.sites))      # always over ALL sites for a stable shared scale

    names = args.only or cfg.raw.get("figures") or list(FIGURES.names())
    made = []
    for name in names:
        fn = FIGURES[name]; scope = getattr(fn, "scope", "comparison")
        targets = ([(sk, figroot / sk) for sk in sites] if scope == "region"
                   else [(None, figroot / "comparison")])
        for site, out in targets:
            out.mkdir(parents=True, exist_ok=True)
            fctx = SimpleNamespace(cfg=cfg, manifest=manifest, sites=sites, site=site, out=out, ranges=ranges)
            try:
                r = fn(fctx) or []
                made.extend(r)
                if r:
                    log.info("figure '%s'%s: %d file(s)", name, f" [{site}]" if site else "", len(r))
            except Exception as e:  # noqa: BLE001
                log.warning("figure '%s'%s failed (continuing): %s", name, f" [{site}]" if site else "", e)

    if args.push and made:
        from mangrove.drive import Drive
        drv = Drive(cfg.drive_remote, cfg.drive_root)
        for p in made:
            rel = Path(p).relative_to(figroot)
            try:
                drv.push(p, f"figures/{rel}")
            except Exception as e:  # noqa: BLE001
                log.warning("push failed %s: %s", p, e)
    print(f"made {len(made)} figures under {figroot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Logical catalog — a read-only organisational *view* over the flat physical store.

The raw exports live as flat files (``feat_s2_<site>_<year>.tif`` …) and the manifest is a flat
key→entry map; neither is reorganised (zero risk to the 437 GiB on Drive). This module derives a
site / country / category organisation *from* the manifest + config, so a human (or a fresh session)
can see "what exists, per site, per kind, with status/size" without trawling raw filenames.

``build_catalog`` returns the structure; ``write_catalog`` persists ``catalog.json`` (machine) and
``catalog.md`` (human) under ``outputs/``. It is a view, not a resolver — runners never depend on it.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .logging_utils import get_logger

log = get_logger("catalog")


def categorize(key: str, sites: list[str]) -> tuple[str, str | None]:
    """Map a manifest key -> (category, site_or_None).

    Keys look like ``export.features_s2.<site>.<year>``, ``P4.extent.<site>``,
    ``download.psmsl.<id>``, ``P2.<exporter>.<site>``. The category is the key with the site token
    and any trailing numeric (year/id) stripped, so artifacts of the same kind group together.
    """
    site = next((s for s in sites if f".{s}" in f".{key}." or key.endswith(s)
                 or f"{s}." in key or f".{s}" in key), None)
    parts = key.split(".")
    cat_parts = [p for p in parts if p != site and not p.isdigit()]
    return ".".join(cat_parts) or key, site


def build_catalog(cfg, manifest) -> dict[str, Any]:
    sites = list(cfg.sites)
    entries = manifest.all()

    per_site: dict[str, dict[str, Any]] = {}
    for sk in sites:
        s = cfg.site(sk)
        per_site[sk] = {
            "country": s.country, "name": s.name, "state": s.state,
            "model_group": s.model_group, "area_km2": s.area_km2,
            "categories": defaultdict(lambda: {"done": 0, "failed": 0, "bytes": 0}),
        }
    global_cats: dict[str, dict[str, int]] = defaultdict(lambda: {"done": 0, "failed": 0, "bytes": 0})

    for key, e in entries.items():
        cat, site = categorize(key, sites)
        status = e.get("status", "unknown")
        nbytes = int(e.get("bytes", 0) or 0)
        bucket = per_site[site]["categories"][cat] if site in per_site else global_cats[cat]
        if status == "done":
            bucket["done"] += 1
        elif status == "failed":
            bucket["failed"] += 1
        bucket["bytes"] += nbytes

    by_country: dict[str, list[str]] = defaultdict(list)
    for sk in sites:
        by_country[cfg.site(sk).country].append(sk)

    # make defaultdicts plain dicts for JSON
    for sk in per_site:
        per_site[sk]["categories"] = {k: dict(v) for k, v in per_site[sk]["categories"].items()}

    done = sum(1 for e in entries.values() if e.get("status") == "done")
    failed = sum(1 for e in entries.values() if e.get("status") == "failed")
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "totals": {"entries": len(entries), "done": done, "failed": failed,
                   "sites": len(sites), "countries": len(by_country)},
        "by_country": {c: sorted(v) for c, v in by_country.items()},
        "sites": per_site,
        "global": {k: dict(v) for k, v in global_cats.items()},
    }


def _to_markdown(cat: dict[str, Any]) -> str:
    t = cat["totals"]
    lines = [f"# Artifact catalog ({cat['generated_utc']})", "",
             f"{t['done']} done / {t['failed']} failed across {t['entries']} manifest entries · "
             f"{t['sites']} sites · {t['countries']} countries", ""]
    for country, sks in cat["by_country"].items():
        lines.append(f"## {country}")
        for sk in sks:
            s = cat["sites"][sk]
            cats = s["categories"]
            ndone = sum(c["done"] for c in cats.values())
            nfail = sum(c["failed"] for c in cats.values())
            gib = sum(c["bytes"] for c in cats.values()) / 2**30
            flag = "" if not nfail else f" · ⚠ {nfail} failed"
            lines.append(f"- **{s['name']}** ({sk}, group={s['model_group']}): "
                         f"{ndone} artifacts, {gib:.1f} GiB{flag}")
        lines.append("")
    if cat["global"]:
        lines.append("## global / non-site")
        for k, v in sorted(cat["global"].items()):
            lines.append(f"- {k}: {v['done']} done, {v['failed']} failed")
    return "\n".join(lines) + "\n"


def write_catalog(cfg, manifest, out_dir: str | Path | None = None) -> Path:
    out = Path(out_dir) if out_dir else cfg.path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    cat = build_catalog(cfg, manifest)
    (out / "catalog.json").write_text(json.dumps(cat, indent=2, sort_keys=True))
    md = out / "catalog.md"
    md.write_text(_to_markdown(cat))
    log.info("catalog: %s entries -> %s", cat["totals"]["entries"], md)
    return md

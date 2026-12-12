"""Site-major modelling driver (P4-P8) with adaptive, Drive-verified eviction.

Realises the data-residency policy (Drive = source of truth, Ada /scratch = ephemeral cache): runs the
full modelling chain ONE site at a time, and once a site's outputs are durably on Drive it may evict
that site's pulled raw inputs when free space is tight — bounding the working footprint to roughly one
site at a time (peak ~94 GiB for Sundarbans) instead of accumulating all 7 (~170-180 GiB).

Safety invariant (honours "never corrupt/lose data"): eviction deletes a local raw file ONLY when
``drive.verify`` confirms a byte-identical copy exists on Drive. A file not verified durable is KEPT.
Default is evict=False (with 770 GB free nothing needs evicting); pass evict=True for tight scratch.
"""
from __future__ import annotations

from ..logging_utils import get_logger
from ..diskutil import free_bytes, human
from . import module1, module2, module3, module4, synthesis

log = get_logger("run.modelling")


def _site_raw_files(cfg, site_key):
    """Local raw inputs a site pulls (flat at data/raw), as concrete paths that currently exist."""
    raw = cfg.path("data") / "raw"
    patterns = [f"feat_s2_{site_key}_*.tif", f"feat_ls_{site_key}_*.tif", f"labels_{site_key}.csv",
                f"gedi_{site_key}.csv", f"gedi_ls_{site_key}.csv", f"fabdem_{site_key}.tif",
                f"viirs_{site_key}.tif", f"climate_era5_{site_key}.csv",
                f"climate_oisst_{site_key}.csv", f"nexgddp_{site_key}_*.csv"]
    files: list = []
    for pat in patterns:
        files += sorted(raw.glob(pat))
    return files


def evict_site_raw(cfg, drive, site_key) -> tuple[int, int]:
    """Delete this site's local raw inputs ONLY where verified durable on Drive (flat at root).
    Returns (freed_bytes, kept_unverified)."""
    freed = kept = 0
    for f in _site_raw_files(cfg, site_key):
        try:
            durable = drive.verify(f, f.name)        # raw is flat at the Drive root -> rel = name
        except Exception:  # noqa: BLE001
            durable = False
        if durable:
            freed += f.stat().st_size
            f.unlink()
        else:
            kept += 1
            log.warning("eviction KEEP (not verified on Drive): %s", f)
    log.info("evicted %s of %s raw (kept %d unverified)", human(freed), site_key, kept)
    return freed, kept


def run_modelling(cfg, manifest, drive, sites, *, train=True, project=True,
                  evict=False, low_water_gib=200) -> None:
    """Run P4-P8 site-major. With evict=True, after each site (outputs already pushed+verified by the
    runners) evict that site's raw IF free space < low_water_gib. Synthesis (cross-site) runs once."""
    low_water = low_water_gib * 2 ** 30
    # P6 (MVI) is CROSS-SITE so it runs once after the per-site loop (not per site); P7 does not use the
    # MVI, so per-site P4/P5/P7 first, then cross-site P6, then synthesis.
    phases = [("P4", lambda s: module1.run(cfg, manifest, drive, s)),
              ("P5", lambda s: module2.run(cfg, manifest, drive, s)),
              ("P7", lambda s: module4.run(cfg, manifest, drive, s, train=train, project=project))]
    for sk in sites:
        log.info("===== modelling site %s =====", sk)
        for name, fn in phases:
            try:
                fn(sk)
            except Exception as e:  # noqa: BLE001  — isolate per (site, phase)
                log.error("%s %s failed: %s", name, sk, e)
        if evict:
            free = free_bytes(cfg.path("data"))
            if free < low_water:
                log.info("free %s < low-water %s -> evicting %s raw", human(free), human(low_water), sk)
                evict_site_raw(cfg, drive, sk)
            else:
                log.info("free %s >= low-water %s -> keep %s raw (avoid re-download)",
                         human(free), human(low_water), sk)
    try:                                            # P6 cross-site MVI over all sites (consistent weights)
        module3.run_all(cfg, manifest, drive, sites)
    except Exception as e:  # noqa: BLE001
        log.error("P6 cross-site MVI failed: %s", e)
    try:
        synthesis.run(cfg, manifest, drive, sites)
    except Exception as e:  # noqa: BLE001
        log.error("P8 synthesis failed: %s", e)

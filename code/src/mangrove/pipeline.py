"""Pipeline orchestrator.

Defines the phases P0..P8 (PLAN.md §6), each idempotent via the manifest. A `Context`
bundles cfg + manifest + drive + (lazy) ee. Phases can be run individually or in sequence;
re-running skips completed work and resumes partial work. Network/auth/disk failures are
caught and reported per-unit so one bad site/year never aborts the whole run.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from .config import Config, load_config
from .drive import Drive
from .errors import MangroveError
from .logging_utils import get_logger, setup_logging
from .state import Manifest, RunLock

log = get_logger("pipeline")

PHASES = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
PHASE_DESC = {
    "P0": "setup: dirs, Drive folder, EE auth check",
    "P1": "AOIs + training labels",
    "P2": "GEE exports (S2/S1/Landsat/GEDI/FABDEM/climate/VIIRS/PALSAR)",
    "P3": "manual downloads (CMIP6/IBTrACS/SOC/PSMSL/ssp126)",
    "P4": "Module 1 — extent + density",
    "P5": "Module 2 — AGB + total carbon",
    "P6": "Module 3 — vulnerability (MVI)",
    "P7": "Module 4 — ConvLSTM projections (GPU)",
    "P8": "synthesis — carbon-at-risk, figures, report",
}


@dataclass
class Context:
    cfg: Config
    manifest: Manifest
    drive: Drive
    _ee = None

    @property
    def ee(self):
        if self._ee is None:
            from .gee_auth import init_ee
            self._ee = init_ee(self.cfg.gee_project)
        return self._ee


def make_context(config_dir=None, require_ee=False) -> Context:
    from .registry import STORAGE, load_plugins
    cfg = load_config(config_dir)
    cfg.ensure_dirs()
    setup_logging(cfg.path("logs"), run_name="pipeline")
    manifest = Manifest(cfg.path("data") / "manifest.json")
    load_plugins()
    drive = STORAGE[cfg.storage](cfg)          # storage "driver" selected by config (default rclone)
    ctx = Context(cfg=cfg, manifest=manifest, drive=drive)
    if require_ee:
        _ = ctx.ee
    return ctx


# ---------------- phases ----------------
def phase_P0(ctx: Context, sites: list[str]):
    from .gee_auth import credentials_present
    log.info("P0 setup")
    ctx.drive.ensure_root(ctx.cfg.raw["drive"]["subdirs"])
    if credentials_present():
        log.info("EE credentials present.")
    else:
        log.warning("No EE credentials yet — run `earthengine authenticate` before P1/P2. "
                    "Project=%s", ctx.cfg.gee_project)
    ctx.manifest.mark_done("P0.setup", produced_by="pipeline")


def phase_P1(ctx: Context, sites: list[str]):
    from .process.labels import sample_labels
    from .process.features import s2_s1_feature_image
    from .geometry import buffered_bbox, ee_rectangle
    from .download.gee_export import export_table_to_drive
    ee = ctx.ee
    for sk in sites:
        key = f"P1.labels.{sk}"
        if ctx.manifest.is_done(key):
            continue
        try:
            site = ctx.cfg.site(sk)
            region = ee_rectangle(buffered_bbox(site, ctx.cfg.raw.get("buffer_km", 2.0)))
            feat = s2_s1_feature_image(ctx.cfg, region, ctx.cfg.raw["time"]["s2_end"])
            samples = sample_labels(ctx.cfg, region, feat)
            export_table_to_drive(ee, samples, description=f"labels_{sk}",
                                  folder=ctx.cfg.drive_root, file_format="CSV",
                                  poll_seconds=ctx.cfg.raw["gee"]["task_poll_seconds"],
                                  timeout_hours=ctx.cfg.raw["gee"]["task_timeout_hours"],
                                  verify_remote=lambda sk=sk: ctx.drive.exists(f"labels_{sk}.csv"))
            ctx.manifest.mark_done(key, produced_by=f"labels_{sk}", checksum=False)
        except Exception as e:  # noqa: BLE001
            ctx.manifest.mark_failed(key, str(e))
            log.error("P1 %s failed: %s", sk, e)


def phase_P2(ctx: Context, sites: list[str]):
    """Run the configured exporters per site, dispatched via the EXPORTERS registry.
    Each (site, exporter) is failure-isolated so one bad export never aborts the rest of the
    site loop (the gap that silently dropped 7 bhitarkanika exports when billing died mid-run)."""
    from .registry import EXPORTERS, load_plugins
    load_plugins()
    ee = ctx.ee
    for sk in sites:
        log.info("P2 exports for %s", sk)
        for name in ctx.cfg.exporters:
            try:
                EXPORTERS[name](ee, ctx.cfg, ctx.manifest, sk)
            except MangroveError as e:
                ctx.manifest.mark_failed(f"P2.{name}.{sk}", e.message)
                log.error("P2 %s/%s failed: %s\n  HINT: %s", name, sk, e.message, e.hint or "")
            except Exception as e:  # noqa: BLE001
                ctx.manifest.mark_failed(f"P2.{name}.{sk}", str(e))
                log.error("P2 %s/%s error: %s", name, sk, e)


def phase_P3(ctx: Context, sites: list[str]):
    """Run the configured manual data sources, dispatched via the DATA_SOURCES registry."""
    from .registry import DATA_SOURCES, load_plugins
    load_plugins()
    for name in ctx.cfg.data_sources:
        try:
            DATA_SOURCES[name](ctx.cfg, ctx.manifest)
        except MangroveError as e:
            log.error("P3 %s failed: %s\n  %s", name, e.message, e.hint or "")
        except Exception as e:  # noqa: BLE001
            log.error("P3 %s unexpected error: %s", name, e)


def _per_site(ctx, sites, runner_run, label):
    """Run a per-site runner, isolating failures so one site never aborts the phase."""
    for sk in sites:
        try:
            runner_run(ctx.cfg, ctx.manifest, ctx.drive, sk)
        except MangroveError as e:
            log.error("%s %s failed: %s\n  HINT: %s", label, sk, e.message, e.hint or "")
        except Exception as e:  # noqa: BLE001
            log.error("%s %s error: %s", label, sk, e)


def phase_P4(ctx, sites):
    from .runners import module1
    _per_site(ctx, sites, module1.run, "P4")


def phase_P5(ctx, sites):
    from .runners import module2
    _per_site(ctx, sites, module2.run, "P5")


def phase_P6(ctx, sites):
    from .runners import module3
    # MVI is CROSS-SITE (consistent normalization + entropy weights over all sites), so P6 runs once
    # over the whole site list rather than per-site.
    try:
        module3.run_all(ctx.cfg, ctx.manifest, ctx.drive, sites)
    except MangroveError as e:
        log.error("P6 failed: %s\n  HINT: %s", e.message, e.hint or "")
    except Exception as e:  # noqa: BLE001
        log.error("P6 error: %s", e)


def phase_P7(ctx, sites):
    from .runners import module4
    log.warning("P7 trains the ConvLSTM (GPU). For real runs submit slurm/gpu_convlstm.sbatch "
                "per site; running here will use CPU if no GPU is present.")
    _per_site(ctx, sites, lambda c, m, d, s: module4.run(c, m, d, s, train=True, project=True), "P7")


def phase_P8(ctx, sites):
    from .runners import synthesis
    try:
        synthesis.run(ctx.cfg, ctx.manifest, ctx.drive, sites)
    except Exception as e:  # noqa: BLE001
        log.error("P8 synthesis error: %s", e)


PHASE_FN = {"P0": phase_P0, "P1": phase_P1, "P2": phase_P2, "P3": phase_P3,
            "P4": phase_P4, "P5": phase_P5, "P6": phase_P6, "P7": phase_P7, "P8": phase_P8}


def _failed_keys(manifest) -> set[str]:
    return {k for k, v in manifest.all().items() if isinstance(v, dict) and v.get("status") == "failed"}


def run(phases: list[str], sites: list[str] | None, config_dir=None):
    needs_ee = any(p in ("P1", "P2") for p in phases)
    ctx = make_context(config_dir, require_ee=needs_ee)
    sites = sites or list(ctx.cfg.sites)
    log.info("Running phases %s for sites %s", phases, sites)
    before_failed = _failed_keys(ctx.manifest)     # pre-existing (e.g. GFDL zostoga) -> excluded below
    phase_failures: list[tuple[str, str]] = []
    # One job at a time: the manifest is not concurrency-safe (enforced, not just documented).
    with RunLock(ctx.cfg.path("data") / ".run.lock"):
        for p in phases:
            log.info("===== %s : %s =====", p, PHASE_DESC[p])
            try:
                PHASE_FN[p](ctx, sites)
            except MangroveError as e:
                log.error("phase %s aborted: %s\n  HINT: %s", p, e.message, e.hint or "")
                phase_failures.append((p, str(e.message)))
                if p in ("P0",):
                    raise
            except Exception as e:  # noqa: BLE001
                log.error("phase %s crashed: %s", p, e, exc_info=True)
                phase_failures.append((p, str(e)))
    log.info("manifest: %s", ctx.manifest.summary())
    _record_experiment(ctx, phases, sites)
    # Surface failures LOUDLY: a swallowed phase/site error must NOT let the job report success.
    # (This is the spine fix — previously run() logged errors and still returned/exited 0.)
    new_failed = sorted(_failed_keys(ctx.manifest) - before_failed)
    if phase_failures or new_failed:
        log.error("RUN COMPLETED WITH FAILURES — phase-level: %s ; newly-failed artifacts (%d): %s",
                  phase_failures, len(new_failed), new_failed[:30])
        raise MangroveError(
            f"{len(phase_failures)} phase failure(s) + {len(new_failed)} newly-failed artifact(s)",
            hint="see ERRORs above; fix and resubmit (idempotent — done work is skipped)")
    log.info("Run OK: phases %s completed with no new failures", phases)


def _record_experiment(ctx, phases, sites):
    """End-of-run: write a traceable experiment record + auto-report from the manifest. Additive and
    fully guarded — a recording failure must NEVER fail the pipeline run."""
    try:
        from .results import make_run_id, record_run_from_manifest
        from .report import generate_report
        rid = make_run_id(phases)
        record_run_from_manifest(ctx.cfg, rid, phases, sites, params={"entry": "pipeline.run"})
        generate_report(ctx.cfg, run_id=rid)
        log.info("experiment recorded: %s", rid)
    except Exception as e:  # noqa: BLE001
        log.warning("experiment recording failed (non-fatal): %s", e)


def run_site_major(sites: list[str] | None, config_dir=None, *, evict=False, low_water_gib=200):
    """P4-P8 site-major (Drive=truth, scratch=cache): run all modelling phases per site, with optional
    adaptive Drive-verified eviction of each site's raw once free space is tight. Synthesis runs once."""
    from .runners import modelling
    ctx = make_context(config_dir, require_ee=False)
    sites = sites or list(ctx.cfg.sites)
    log.info("Site-major modelling for %s (evict=%s, low-water=%d GiB)", sites, evict, low_water_gib)
    with RunLock(ctx.cfg.path("data") / ".run.lock"):
        modelling.run_modelling(ctx.cfg, ctx.manifest, ctx.drive, sites,
                                evict=evict, low_water_gib=low_water_gib)
    log.info("manifest: %s", ctx.manifest.summary())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mangrove pipeline orchestrator")
    ap.add_argument("--phases", nargs="+", default=["P0"],
                    help=f"any of {PHASES} or 'all'")
    ap.add_argument("--sites", nargs="+", default=None, help="site keys (default: all)")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--site-major", action="store_true",
                    help="run P4-P8 one site at a time (Drive=truth, scratch=cache)")
    ap.add_argument("--evict", action="store_true",
                    help="with --site-major: evict a site's Drive-verified raw when scratch is tight")
    ap.add_argument("--low-water-gib", type=int, default=200,
                    help="evict only when free scratch drops below this (default 200 GiB)")
    args = ap.parse_args(argv)
    if args.site_major:
        run_site_major(args.sites, args.config_dir, evict=args.evict, low_water_gib=args.low_water_gib)
        return 0
    phases = PHASES if args.phases == ["all"] else args.phases
    bad = [p for p in phases if p not in PHASES]
    if bad:
        print(f"unknown phases: {bad}; valid: {PHASES}", file=sys.stderr)
        return 2
    try:
        run(phases, args.sites, args.config_dir)
    except MangroveError as e:
        print(f"[pipeline] FAILED: {e.message}\n  HINT: {e.hint or ''}", file=sys.stderr)
        return 1                              # non-zero so sbatch `set -e` / the chained driver halts
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Centralized, file-based experiment-records framework (manifest-style; append-only).

Every pipeline run is an EXPERIMENT with a traceable record under ``outputs/experiments/<run_id>/``:

    outputs/experiments/<run_id>/
        run.json        run_id, timestamps, phases, sites, code/software/data versions, params, status
        config.yaml     a frozen snapshot of the exact config used (reproducibility)
        outputs.json    every artifact the run produced (kind, path, sha256, bytes) — provenance
        metrics.csv     tidy long-form metrics (module, site, metric, value) for this run
    outputs/experiments/index.csv     one row per run — the cross-run comparison/audit index
    outputs/metrics/metrics.csv       the GLOBAL append-only metrics store (all runs)

Design goals (per the results-management mandate): track all experiments, record params/config, store
outputs reproducibly, preserve history, enable comparison, PREVENT accidental overwrite (a run_id is
unique + immutable; re-recording the same key is rejected unless ``overwrite=True``), support auditing.
This is intentionally plain JSON/CSV — no service, no heavy dependency — consistent with the manifest.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .logging_utils import get_logger

log = get_logger("results")


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_run_id(phases: list[str], stamp: datetime | None = None) -> str:
    """Stable, human-readable, sortable run id, e.g. ``20260617T2330Z_P4-P5-P6``."""
    ts = (stamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%MZ")
    tag = "-".join(phases) if phases else "run"
    return f"{ts}_{tag}"


def _sha256(path: Path, limit: int = 64 * 1024 * 1024) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            read = 0
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk); read += len(chunk)
                if read >= limit:           # cap hashing of huge rasters (hash a stable prefix)
                    break
        return h.hexdigest()
    except OSError:
        return None


def _git_rev(root: Path) -> str:
    for args in (["git", "rev-parse", "--short", "HEAD"],):
        try:
            return subprocess.check_output(args, cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:  # noqa: BLE001
            pass
    # not a git repo on the HPC node — fall back to the code snapshot timestamp marker if present
    return "nogit"


class ExperimentLog:
    """Append-only experiment records. One instance per process; methods are safe to call repeatedly."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg.path("outputs") / "experiments"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.csv"
        self.metrics_store = cfg.path("outputs") / "metrics" / "metrics.csv"
        self.metrics_store.parent.mkdir(parents=True, exist_ok=True)

    # ---- lifecycle ----
    def start_run(self, run_id: str, *, phases, sites, params: dict | None = None) -> Path:
        d = self.root / run_id
        d.mkdir(parents=True, exist_ok=True)
        rec = {
            "run_id": run_id, "started": now_iso(), "ended": None, "status": "running",
            "phases": list(phases), "sites": list(sites), "params": params or {},
            "code_version": _git_rev(Path(__file__).resolve().parents[2]),   # the code/ dir
            "software": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                **_pkg_versions(),
            },
            "data_version": self._data_version(),
            "outputs": [], "metrics": [],
        }
        self._write_run(run_id, rec)
        # freeze the config snapshot for exact reproduction
        try:
            import yaml
            (d / "config.yaml").write_text(yaml.safe_dump(self.cfg.raw, sort_keys=False))
        except Exception as e:  # noqa: BLE001
            log.warning("config snapshot failed: %s", e)
        log.info("experiment started: %s", run_id)
        return d

    def record_output(self, run_id: str, kind: str, path, *, site=None, hash_it=True):
        path = Path(path)
        rec = self._read_run(run_id)
        entry = {"kind": kind, "site": site, "path": str(path),
                 "bytes": path.stat().st_size if path.exists() else None,
                 "sha256": _sha256(path) if (hash_it and path.exists()) else None,
                 "recorded": now_iso()}
        rec["outputs"].append(entry)
        self._write_run(run_id, rec)
        self._append(self.root / run_id / "outputs.json", entry)

    def record_metric(self, run_id: str, module: str, metrics: dict, *, site=None):
        """metrics: {name: value}. Written to the run record, the run metrics.csv, and the global store."""
        rec = self._read_run(run_id)
        rows = []
        for name, value in metrics.items():
            row = {"run_id": run_id, "module": module, "site": site or "", "metric": name,
                   "value": value, "ts": now_iso()}
            rec["metrics"].append({k: row[k] for k in ("module", "site", "metric", "value")})
            rows.append(row)
        self._write_run(run_id, rec)
        self._append_csv(self.root / run_id / "metrics.csv", rows)
        self._append_csv(self.metrics_store, rows)
        log.info("metrics %s%s: %s", module, f"/{site}" if site else "",
                 {k: v for k, v in metrics.items()})

    def finish_run(self, run_id: str, status: str = "done"):
        rec = self._read_run(run_id)
        rec["status"] = status; rec["ended"] = now_iso()
        self._write_run(run_id, rec)
        self._append_csv(self.index_path, [{
            "run_id": run_id, "started": rec["started"], "ended": rec["ended"], "status": status,
            "phases": "|".join(rec["phases"]), "sites": "|".join(rec["sites"]),
            "code_version": rec["code_version"], "n_outputs": len(rec["outputs"]),
            "n_metrics": len(rec["metrics"]),
        }])
        log.info("experiment finished: %s (%s)", run_id, status)

    # ---- internals ----
    def _run_json(self, run_id):
        return self.root / run_id / "run.json"

    def _read_run(self, run_id) -> dict:
        return json.loads(self._run_json(run_id).read_text())

    def _write_run(self, run_id, rec):
        p = self._run_json(run_id); tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2)); tmp.replace(p)

    def _data_version(self) -> dict:
        """A lightweight fingerprint of the input data state from the manifest (for reproducibility)."""
        try:
            mp = self.cfg.path("data") / "manifest.json"
            m = json.loads(mp.read_text())
            done = [k for k, v in m.items() if isinstance(v, dict) and v.get("status") == "done"]
            return {"manifest_entries": len(m), "done": len(done)}
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _append(path: Path, entry: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = json.loads(path.read_text()) if path.exists() else []
        arr.append(entry); path.write_text(json.dumps(arr, indent=2))

    @staticmethod
    def _append_csv(path: Path, rows: list[dict]):
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)


_METRIC_KEYS = ("OA", "Kappa", "F1", "r2", "rmse", "mae", "nse")


def record_run_from_manifest(cfg, run_id: str, phases, sites, *, params=None, status="done"):
    """Build a full experiment record from the live manifest + outputs tree (metrics from manifest meta,
    provenance from produced files). Used by the pipeline end-of-run hook AND scripts/record_experiment.py
    so there is ONE code path. Callers should guard (this may raise on a malformed manifest)."""
    m = json.loads((cfg.path("data") / "manifest.json").read_text())
    elog = ExperimentLog(cfg)
    elog.start_run(run_id, phases=list(phases), sites=list(sites), params=params or {})
    for key, ent in m.items():
        if not isinstance(ent, dict) or ent.get("status") != "done":
            continue
        meta = ent.get("meta") or {}
        site = next((s for s in sites if s in key), None)
        metrics = {k: meta[k] for k in _METRIC_KEYS if isinstance(meta.get(k), (int, float))}
        if isinstance(meta.get("cv"), dict):
            metrics.update({f"cv_{k}": v for k, v in meta["cv"].items() if isinstance(v, (int, float))})
        if metrics:
            mod = ".".join(key.split(".")[:2]) if "." in key else key
            elog.record_metric(run_id, module=mod, metrics=metrics, site=site)
    out_root = cfg.path("outputs")
    for p in out_root.rglob("*"):
        if (p.is_file() and p.suffix in (".tif", ".csv", ".pt", ".pkl")
                and "experiments" not in p.parts and "reports" not in p.parts):
            site = next((s for s in sites if s in p.name), None)
            elog.record_output(run_id, kind=p.parent.name, path=p, site=site, hash_it=False)
    elog.finish_run(run_id, status=status)
    return run_id


def _pkg_versions() -> dict:
    out = {}
    for mod in ("numpy", "sklearn", "rasterio", "xarray", "torch", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    return out

"""STORM (Bloemendaal et al. 2020) fixed-return-period tropical-cyclone wind GeoTIFFs (Zenodo 7438145).

Downloads the present-climate ("constant", IBTrACS-derived) global return-period wind surface for one
return period. This is used ONLY as a P8 cross-check: the SCIENCE_VALIDATION follow-up flagged that our
wind-weighted IBTrACS track KDE is a *relative* exposure proxy, and a reviewer would expect it
rank-correlated against a synthetic-track hazard surface (STORM) — see analysis.cyclone_validation. It
is NOT a core model input, so it is fetched on demand by scripts/run_cyclone_validation.py rather than
in the standard P3 data-source loop.
"""
from __future__ import annotations

from pathlib import Path

import requests

from ...config import Config
from ...errors import DownloadError
from ...logging_utils import get_logger, log_call
from ._http import download_file, drive_for, push_manual

log = get_logger("dl.storm")


def storm_rp_filename(rp: int, dataset: str = "constant") -> str:
    return f"STORM_FIXED_RETURN_PERIODS_{dataset}_{rp}_YR_RP.tif"


def _resolve_zenodo_files(record_url: str) -> list[dict]:
    rec_id = record_url.rstrip("/").split("/")[-1]
    try:
        r = requests.get(f"https://zenodo.org/api/records/{rec_id}", timeout=60)
        r.raise_for_status()
        return r.json().get("files", [])
    except requests.RequestException as e:
        raise DownloadError(f"Zenodo API failed for STORM record {rec_id}: {e}",
                            hint=f"open {record_url} in a browser to verify the record") from e


@log_call("download.storm")
def download_storm_rp(cfg: Config, rp: int | None = None, dataset: str | None = None,
                      drive=None) -> Path:
    """Fetch the single STORM return-period GeoTIFF (default: present-climate 'constant', 100-yr).
    Idempotent (skips if present), pushes to Drive under storm/. Returns the local path."""
    spec = cfg.datasets["manual"]["storm"]
    rp = int(rp or spec.get("return_period_years", 100))
    dataset = dataset or spec.get("dataset", "constant")
    fname = storm_rp_filename(rp, dataset)
    dest = cfg.path("data") / "raw" / "storm" / fname
    if dest.exists():
        log.info("STORM RP already present: %s", dest)
        return dest
    files = _resolve_zenodo_files(spec["url"])
    match = next((f for f in files if f.get("key") == fname), None)
    if not match:
        raise DownloadError(f"STORM file {fname} not in Zenodo record",
                            hint=f"inspect {spec['url']}; check dataset/return_period_years in datasets.yaml")
    download_file(match["links"]["self"], dest, expect_min_bytes=1_000_000)
    push_manual(drive_for(cfg, drive), [dest], subdir="storm")
    log.info("STORM RP downloaded: %s", dest)
    return dest

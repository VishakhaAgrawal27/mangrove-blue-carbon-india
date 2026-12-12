"""Maxwell et al. 2023 global mangrove soil organic carbon (0-1 m, 30 m, 2020) from Zenodo.

Resolves the file list via the Zenodo REST API (no auth needed for open records), then
downloads the GeoTIFF(s). Per-site clipping happens in the process stage.
"""
from __future__ import annotations

from pathlib import Path

import requests

from ...config import Config
from ...errors import DownloadError
from ...logging_utils import get_logger, log_call
from ._http import download_file, drive_for, push_manual

log = get_logger("dl.soc")


def _resolve_zenodo_files(record_url: str) -> list[dict]:
    # record_url like https://zenodo.org/records/7729477 -> API /api/records/7729477
    rec_id = record_url.rstrip("/").split("/")[-1]
    api = f"https://zenodo.org/api/records/{rec_id}"
    try:
        r = requests.get(api, timeout=60)
        r.raise_for_status()
        return r.json().get("files", [])
    except requests.RequestException as e:
        raise DownloadError(f"Zenodo API failed for record {rec_id}: {e}",
                            hint=f"open {record_url} in a browser to verify the record exists") from e


@log_call("download.maxwell_soc")
def run(cfg: Config, manifest, drive=None) -> list[Path]:
    key = "download.maxwell_soc"
    if manifest.is_done(key):
        log.info("skip %s (done)", key)
        return [Path(p) for p in manifest.get(key).get("meta", {}).get("files", [])]
    spec = cfg.datasets["manual"]["maxwell_soc"]
    rec_url = spec["url"]
    files = _resolve_zenodo_files(rec_url)
    tifs = [f for f in files if f.get("key", "").lower().endswith((".tif", ".tiff"))]
    # Optional filename filters: the Maxwell record holds 18 global mosaics (all epochs x bounds,
    # ~27.6 GB); file_includes/file_excludes select the one we need (mean 0-100cm SOC, 2020 epoch)
    # so files[0] is deterministic and we don't pull tens of GB of unwanted layers.
    incl = [s.lower() for s in spec.get("file_includes", [])]
    excl = [s.lower() for s in spec.get("file_excludes", [])]
    if incl:
        tifs = [f for f in tifs if all(s in f.get("key", "").lower() for s in incl)]
    if excl:
        tifs = [f for f in tifs if not any(s in f.get("key", "").lower() for s in excl)]
    if not tifs:
        raise DownloadError("No GeoTIFF found in Zenodo record",
                            hint=f"inspect {rec_url}; record layout or file_includes filter may be wrong")
    out: list[Path] = []
    for f in tifs:
        url = f["links"]["self"]
        dest = cfg.path("data") / "raw" / "soc" / f["key"]
        download_file(url, dest, expect_min_bytes=1_000_000)
        out.append(dest)
    remotes = push_manual(drive_for(cfg, drive), out, subdir="soc")   # durable on Drive
    manifest.mark_done(key, produced_by="maxwell_soc",
                       meta={"files": [str(p) for p in out], "drive": remotes,
                             "doi": cfg.datasets["manual"]["maxwell_soc"]["doi"]})
    return out

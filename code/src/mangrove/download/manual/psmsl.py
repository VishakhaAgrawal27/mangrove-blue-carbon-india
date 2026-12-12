"""PSMSL annual RLR tide-gauge data — used to calibrate relative SLR (includes local land motion)."""
from __future__ import annotations

from pathlib import Path

from ...config import Config
from ...logging_utils import get_logger, log_call
from ._http import download_file, drive_for, push_manual

log = get_logger("dl.psmsl")

# Nearest PSMSL RLR tide-gauges per site, verified against the RLR annual filelist (id;lat;lon;
# name) by great-circle distance to each site centroid and by record length (valid years).
# Listed nearest-first; _psmsl_trend uses the first station whose .rlrdata exists with >=10 valid
# years. PSMSL is only the FALLBACK for the SLR threshold (CMIP6 relative SLR is preferred).
# NOTE: the prior first-cut IDs (1390/1442/2141) were wrong — they resolved to Japanese stations
# (Murotomisaki/Hanasaki) or were absent from the RLR list; corrected below.
STATIONS = {
    # Diamond Harbour (50 km, 66 valid yr 1948-2015); Haldia (52 km, 52 yr 1971-2024) fallback.
    "sundarbans": [543, 1270],
    # Kandla (64 km, 55 yr 1950-2024); Okha (68 km, 34 yr) fallback. Vadinar(1943) is 28 km but
    # only 17 yr (2005-2023) — too short for a robust trend, so not used.
    "kachchh": [596, 1395],
    # Visakhapatnam (134 km, 64 yr 1937-2023) — nearest long east-coast record to the Godavari.
    "coringa": [414],
    # Paradip (43 km, 38 yr 1967-2024).
    "bhitarkanika": [1161],
    # Krishna delta sits between Visakhapatnam (306 km, 64 yr) and Chennai (323 km, 52 yr);
    # Visakhapatnam slightly closer and a longer record.
    "krishna": [414, 205],
    # Nagapattinam (54 km, 15 valid yr 1975-2024 — short/sparse but local VLM); Chennai
    # (311 km, 52 yr 1916-2022) robust fallback.
    "muthupet": [1308, 205],
    # Nagapattinam (75 km); Chennai (193 km) fallback.
    "pichavaram": [1308, 205],
}


@log_call("download.psmsl")
def run(cfg: Config, manifest, drive=None) -> list[Path]:
    base = cfg.datasets["manual"]["psmsl"]["url"]
    drv = drive_for(cfg, drive)
    out: list[Path] = []
    seen: set[int] = set()
    for ids in STATIONS.values():
        for sid in ids:
            if sid in seen:
                continue
            seen.add(sid)
            key = f"download.psmsl.{sid}"
            dest = cfg.path("data") / "raw" / "psmsl" / f"{sid}.rlrdata"
            if manifest.is_done(key):
                out.append(dest)
                continue
            url = f"{base}{sid}.rlrdata"
            try:
                download_file(url, dest, expect_min_bytes=50)
                push_manual(drv, [dest], subdir="psmsl")     # durable on Drive
                manifest.mark_done(key, path=dest, produced_by="psmsl")
                out.append(dest)
            except Exception as e:  # noqa: BLE001
                manifest.mark_failed(key, str(e))
                log.warning("psmsl %s failed (non-fatal): %s", sid, e)
    return out

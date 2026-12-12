#!/usr/bin/env python
"""Site windows of the Maxwell et al. (2023) 95 % prediction-interval SOC layers (v4; FINDINGS F-085).

Zenodo record 7727569 (v1.2) serves 1.4-1.6 GB global tiled GeoTIFFs and repeatedly closed full downloads after
about 1 MB. Only the six site windows are needed, so they are read through HTTP range requests (GDAL /vsicurl/)
and saved as small GeoTIFFs: data/raw/soc/clip/<site>__<layer file name>. Window = the site's carbon grid
(outputs/carbon/agb_v3_<site>_2025.tif) plus a 0.01 deg margin, snapped to the source pixel grid.

Gates (pre-registered; nothing is written for a site that fails):
  A  the MEAN layer read remotely over the window equals the same window of the local, md5-verified mean file
     (data/raw/soc, md5 7237cb5f36d32897aaa198b782e2387a = Zenodo) -> the remote path returns the archived bytes;
  B  resample_to_grid(window file of the local mean) equals resample_to_grid(global local mean) on the site grid
     -> the margin is wide enough for the bilinear resampling used by the carbon maps. Identical masks are
     required; values may differ by GDAL warper floating-point noise only (tested at Muthupet 2026-10-27: max
     3.05e-5 t/ha on 0.001 % of pixels, because the two sources have different pixel origins), so the tolerance
     is 1e-3 t/ha. Amended from "exactly equal" after that measurement; recorded in P41.
Also reports the share of mangrove-grid pixels with lower <= mean <= upper. Writes data/raw/soc/clip/PROVENANCE.json.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import from_bounds, Window

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code" / "src"))
from mangrove.process.raster import resample_to_grid                            # noqa: E402

SITES = ["muthupet", "krishna", "coringa", "bhitarkanika", "kachchh", "sundarbans"]
REC = "https://zenodo.org/api/records/7727569/files/{}/content"
MEAN = "soc.tha_tnc.mangroves.typology_m_30m_b0..100cm_2019_2020_go_epsg.4326_v1.2.tif"
LOWER = "soc.tha_tnc.mangroves.typology_l.std_30m_b0..100cm_2019_2020_go_epsg.4326_v1.2.tif"
UPPER = "soc.tha_tnc.mangroves.typology_u.std_30m_b0..100cm_2019_2020_go_epsg.4326_v1.2.tif"
MARGIN = 0.01
OUT = ROOT / "data/raw/soc/clip"
TMP = Path("/ssd_scratch/your_username/mangrove_tmp/clip_check")


def window_for(src, b):
    w = from_bounds(b.left - MARGIN, b.bottom - MARGIN, b.right + MARGIN, b.top + MARGIN, src.transform)
    w = Window(int(np.floor(w.col_off)), int(np.floor(w.row_off)), int(np.ceil(w.width)) + 1, int(np.ceil(w.height)) + 1)
    return w


def write(path, arr, src, w):
    prof = src.profile.copy()
    prof.update(height=arr.shape[0], width=arr.shape[1], transform=src.window_transform(w), compress="lzw",
                tiled=True, blockxsize=256, blockysize=256, driver="GTiff")
    prof.pop("photometric", None)
    tmp = path.with_name("." + path.name + ".tmp")
    with rasterio.open(tmp, "w", **prof) as d:
        d.write(arr, 1)
    with rasterio.open(tmp) as d:
        assert d.read(1).shape == arr.shape
    os.replace(tmp, path)


def main():
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "8"); os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "10")
    OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    prov_p = OUT / "PROVENANCE.json"
    prov = json.loads(prov_p.read_text()) if prov_p.exists() else {
        "doc": __doc__.split("\n\n")[0], "record": "10.5281/zenodo.7727569 (v1.2)",
        "urls": {k: REC.format(k) for k in (MEAN, LOWER, UPPER)}, "margin_deg": MARGIN, "sites": {}}
    local = rasterio.open(ROOT / "data/raw/soc" / MEAN)
    for site in SITES:
        t0 = time.time()
        with rasterio.open(ROOT / f"outputs/carbon/agb_v3_{site}_2025.tif") as g:
            gprof = g.profile; gb = g.bounds
        w = window_for(local, gb)
        loc_m = local.read(1, window=w)
        with rasterio.open("/vsicurl/" + REC.format(MEAN)) as r:
            assert r.transform == local.transform and r.shape == local.shape
            rem_m = r.read(1, window=w)
        gate_a = bool(np.array_equal(loc_m, rem_m))
        tmp_m = TMP / f"{site}__{MEAN}"
        write(tmp_m, loc_m, local, w)
        full = resample_to_grid(ROOT / "data/raw/soc" / MEAN, gprof)[0]
        clip = resample_to_grid(tmp_m, gprof)[0]
        same_mask = bool(np.array_equal(np.isnan(full), np.isnan(clip)))
        dmax = float(np.nanmax(np.abs(full - clip))) if same_mask else float("inf")
        gate_b = same_mask and dmax <= 1e-3
        del full, clip
        rec = {"window": [int(w.col_off), int(w.row_off), int(w.width), int(w.height)],
               "gate_A_remote_mean_equals_local": gate_a, "gate_B_clip_resample_max_abs_diff": dmax,
               "gate_B_pass": gate_b}
        print(f"[{site}] window {rec['window']} gate A {gate_a} gate B {gate_b}", flush=True)
        if not (gate_a and gate_b):
            prov["sites"][site] = rec; prov_p.write_text(json.dumps(prov, indent=2))
            raise SystemExit(f"{site}: gate failed -- nothing written for this site")
        nod = local.nodata
        arrs = {}
        for key in (LOWER, UPPER):
            with rasterio.open("/vsicurl/" + REC.format(key)) as r:
                assert r.transform == local.transform and r.shape == local.shape and r.nodata == nod
                arrs[key] = r.read(1, window=w)
            write(OUT / f"{site}__{key}", arrs[key], local, w)
        ok = (loc_m != nod) & (arrs[LOWER] != nod) & (arrs[UPPER] != nod)
        inside = (arrs[LOWER][ok] <= loc_m[ok]) & (loc_m[ok] <= arrs[UPPER][ok])
        rec.update({"valid_px": int(ok.sum()), "frac_lower_le_mean_le_upper": float(inside.mean()) if ok.any() else None,
                    "mean_of_mean": float(loc_m[ok].mean()) if ok.any() else None,
                    "mean_of_lower": float(arrs[LOWER][ok].mean()) if ok.any() else None,
                    "mean_of_upper": float(arrs[UPPER][ok].mean()) if ok.any() else None,
                    "seconds": round(time.time() - t0, 1)})
        prov["sites"][site] = rec; prov_p.write_text(json.dumps(prov, indent=2))
        print(f"[{site}] {json.dumps(rec)}", flush=True)
        tmp_m.unlink()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

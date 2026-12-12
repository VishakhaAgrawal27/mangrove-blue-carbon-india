#!/usr/bin/env python
"""Landsat salinity-index composites for the salinity timing test (P39 step A1).

SI = sqrt(red * green) in surface reflectance: the formula of the published Sentinel-2 salinity
component (mvi_add_salinity.py, SI = sqrt(B4 * B3)), computed from Landsat Collection 2 Level-2 surface
reflectance as the per-pixel January-May median over two periods:
  early  2000-2003  Landsat 5 TM + Landsat 7 ETM+  (all before the ETM+ scan-line failure, 31 May 2003)
  late   2020-2024  Landsat 8 + 9 OLI              (the years of the published Sentinel-2 proxy)
The late composite is the control: early vs late isolates timing, because sensor type is shared.

Imagery is read directly from Microsoft Planetary Computer (STAC search + anonymous SAS token), warped
onto each site's grid without downloading whole scenes. Nothing goes through Earth Engine. Per-scene SI
is written to a temporary on-disk stack under tmp_landsat/, reduced to the median, and deleted.

Grid: EPSG:4326 at three times the analysis-grid spacing (8.98e-5 deg, i.e. 10 m at the equator, read
from outputs/vulnerability/mvi_salinity_<site>.tif), same origin: each composite pixel = 3 x 3 analysis pixels.
Mask: QA_PIXEL bits 0-5 (fill, dilated cloud, cirrus, cloud, cloud shadow, snow); SR DN 0 (fill);
reflectance = DN * 2.75e-5 - 0.2, kept only within [0, 1].

Outputs (new files only):
  outputs/vulnerability/si_landsat_<period>_<site>.tif  band 1 median SI (reflectance), band 2 clear count
  outputs/sdm/landsat_si_composites.json               scenes used, per-site counts and coverage
Usage: python landsat_si_composite.py [--sites s1,s2] [--periods early,late]
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import rasterio, requests
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
PERIODS = {"early": {"years": range(2000, 2004), "platforms": ["landsat-5", "landsat-7"]},
           "late": {"years": range(2020, 2025), "platforms": ["landsat-8", "landsat-9"]}}
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"
CLOUD_MAX = 40
FACTOR = 3                   # composite spacing = 3 x analysis spacing (~30 m)
QA_BAD = 0b111111            # bits 0-5
TMP = ROOT / "tmp_landsat"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE")


def site_grid(site):
    """Composite grid: the analysis grid's origin at exactly 3x its spacing (read from the raster, not
    assumed), so composite pixel (i, j) covers analysis pixels [3i:3i+3, 3j:3j+3]."""
    with rasterio.open(ROOT / f"outputs/vulnerability/mvi_salinity_{site}.tif") as r:
        b = r.bounds; rx, ry = r.res
        assert r.crs.to_epsg() == 4326 and abs(rx - ry) < 1e-12, (site, r.crs, r.res)
        W = -(-r.width // FACTOR); H = -(-r.height // FACTOR)
    return from_origin(b.left, b.top, FACTOR * rx, FACTOR * ry), W, H, (b.left, b.bottom, b.right, b.top)


def search(bbox, period):
    P = PERIODS[period]; items = {}
    for y in P["years"]:
        body = {"collections": ["landsat-c2-l2"], "bbox": list(bbox),
                "datetime": f"{y}-01-01T00:00:00Z/{y}-05-31T23:59:59Z",
                "query": {"platform": {"in": P["platforms"]}, "eo:cloud_cover": {"lt": CLOUD_MAX}},
                "limit": 250}
        url, payload = STAC, body
        while url:
            r = requests.post(url, json=payload, timeout=120); r.raise_for_status(); j = r.json()
            for f in j.get("features", []):
                items[f["id"]] = f
            nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
            url, payload = (nxt[0]["href"], nxt[0].get("body", payload)) if nxt else (None, None)
    return sorted(items.values(), key=lambda f: f["properties"]["datetime"])


def scene_si(item, token, transform, W, H):
    """One scene warped to the site grid -> SI x 10000 as uint16 (0 = no valid observation)."""
    arrs = {}
    with rasterio.Env(**GDAL_ENV):
        for band in ("red", "green", "qa_pixel"):
            href = item["assets"][band]["href"] + "?" + token
            with rasterio.open(href) as src, WarpedVRT(src, crs="EPSG:4326", transform=transform, width=W,
                                                       height=H, resampling=Resampling.nearest,
                                                       nodata=0) as vrt:
                arrs[band] = vrt.read(1)
    red, green, qa = arrs["red"].astype(np.float32), arrs["green"].astype(np.float32), arrs["qa_pixel"]
    ok = (arrs["red"] > 0) & (arrs["green"] > 0) & ((qa & QA_BAD) == 0)
    rr = red * 2.75e-5 - 0.2; gg = green * 2.75e-5 - 0.2
    ok &= (rr >= 0) & (rr <= 1) & (gg >= 0) & (gg <= 1)
    si = np.zeros((H, W), np.uint16)
    si[ok] = np.clip(np.sqrt(rr[ok] * gg[ok]) * 10000.0, 1, 65535).astype(np.uint16)
    return si, int(ok.sum())


def scene_si_retry(item, token_box, transform, W, H, attempts=5):
    """scene_si with retries: Planetary Computer range reads occasionally fail at the connection level
    (GDAL 'response_code=0'), which GDAL's HTTP retry does not cover. Back off, and from the third attempt
    fetch a fresh SAS token. The last error is re-raised (the scene is then recorded as failed)."""
    last = None
    for k in range(attempts):
        try:
            return scene_si(item, token_box[0], transform, W, H)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(15 * (k + 1))
            if k >= 1:
                try:
                    token_box[0] = requests.get(TOKEN, timeout=60).json()["token"]
                except Exception:  # noqa: BLE001
                    pass
    raise last


def composite(site, period, log):
    transform, W, H, bbox = site_grid(site)
    items = search(bbox, period)
    if not items:
        raise SystemExit(f"{site}/{period}: no scenes found -- refusing to write an empty composite")
    token_box = [requests.get(TOKEN, timeout=60).json()["token"]]
    TMP.mkdir(exist_ok=True)
    stack_path = TMP / f"{site}_{period}.u16"
    stack = np.memmap(stack_path, dtype=np.uint16, mode="w+", shape=(len(items), H, W))
    used, failed = [], []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(scene_si_retry, it, token_box, transform, W, H): k for k, it in enumerate(items)}
        for fu in as_completed(futs):
            k = futs[fu]; it = items[k]
            try:
                si, nvalid = fu.result()
                stack[k] = si
                used.append({"id": it["id"], "date": it["properties"]["datetime"][:10],
                             "platform": it["properties"]["platform"],
                             "cloud_cover": it["properties"]["eo:cloud_cover"], "valid_px": nvalid})
            except Exception as e:  # noqa: BLE001  -- a failed scene is recorded, never silently dropped
                stack[k] = 0
                failed.append({"id": it["id"], "error": f"{type(e).__name__}: {str(e)[:160]}"})
    stack.flush()
    log(f"  {site}/{period}: {len(used)} scenes read, {len(failed)} failed, {time.time()-t0:.0f}s")
    if failed and len(failed) > 0.1 * len(items):
        raise SystemExit(f"{site}/{period}: {len(failed)}/{len(items)} scenes failed -- not writing a "
                         f"composite from a partial read: {failed[:3]}")
    med = np.full((H, W), np.nan, np.float32); cnt = np.zeros((H, W), np.uint16)
    for r0 in range(0, H, 256):
        blk = stack[:, r0:r0 + 256, :].astype(np.float32)
        blk[blk == 0] = np.nan
        c = np.isfinite(blk).sum(0)
        with np.errstate(all="ignore"):
            m = np.nanmedian(blk, axis=0) / 10000.0
        med[r0:r0 + 256] = np.where(c > 0, m, np.nan); cnt[r0:r0 + 256] = c
    del stack; stack_path.unlink()                   # stream-and-evict: no scene stack is kept
    out = ROOT / f"outputs/vulnerability/si_landsat_{period}_{site}.tif"
    prof = dict(driver="GTiff", height=H, width=W, count=2, dtype="float32", crs="EPSG:4326",
                transform=transform, nodata=np.nan, compress="deflate", predictor=3, tiled=True)
    with rasterio.open(out, "w", **prof) as d:
        d.write(med, 1); d.write(cnt.astype(np.float32), 2)
        d.set_band_description(1, f"SI median {period} Jan-May"); d.set_band_description(2, "clear count")
    cov = float(np.isfinite(med).mean())
    log(f"  {site}/{period}: wrote {out.name}  coverage={cov:.3f}  median clear obs="
        f"{int(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0}")
    return {"file": str(out.relative_to(ROOT)), "grid": {"W": W, "H": H, "res_deg": transform.a, "bbox": bbox},
            "n_scenes": len(items), "n_used": len(used), "failed": failed, "coverage": round(cov, 4),
            "scenes": sorted(used, key=lambda u: u["date"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(SITES)); ap.add_argument("--periods", default="early,late")
    a = ap.parse_args()
    meta_p = ROOT / "outputs/sdm/landsat_si_composites.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {
        "method": __doc__.split("\n\n")[0], "cloud_max": CLOUD_MAX, "grid_factor": FACTOR,
        "periods": {k: {"years": [min(v["years"]), max(v["years"])], "platforms": v["platforms"]}
                    for k, v in PERIODS.items()}, "sites": {}}
    log = lambda m: print(m, flush=True)
    for s in a.sites.split(","):
        for p in a.periods.split(","):
            done = meta["sites"].get(s, {}).get(p)
            if done and (ROOT / done["file"]).exists() and not done.get("failed"):
                log(f"  {s}/{p}: already written ({done['n_used']} scenes) -- skipped"); continue
            meta["sites"].setdefault(s, {})[p] = composite(s, p, log)
            meta_p.write_text(json.dumps(meta, indent=2))      # written after every unit: resumable
    if TMP.exists() and not any(TMP.iterdir()):
        shutil.rmtree(TMP)
    log("saved -> outputs/sdm/landsat_si_composites.json")


if __name__ == "__main__":
    main()

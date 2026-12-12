"""P8 cyclone cross-check: rank-correlate our wind-weighted IBTrACS track-KDE exposure against the
STORM (Bloemendaal 2020) synthetic-track return-period wind surface.

Why: the SCIENCE_VALIDATION follow-up found the KDE is a defensible *relative* exposure proxy but NOT an
absolute hazard, and that a reviewer would expect it cross-checked against a synthetic-track hazard
surface. If the site rankings agree (high Spearman rho), the "relative proxy" claim is substantiated.

The KDE side is recomputed at each site centroid from IBTrACS via model.vulnerability.cyclone_kde (the
SAME function Module 3 uses), so this validation runs independently of whether P6 has been executed.
ADDITIVE: nothing here feeds the MVI or any projection.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from ..model import vulnerability as V

log = get_logger("cyclone_validation")


def spearman(a, b):
    """Spearman rank correlation (rho, p). Falls back to a rank-Pearson rho if scipy is absent."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    try:
        from scipy.stats import spearmanr
        r = spearmanr(a, b)
        return float(r.correlation), float(r.pvalue)
    except Exception:  # noqa: BLE001
        ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
        if ra.std() == 0 or rb.std() == 0:
            return float("nan"), float("nan")
        return float(np.corrcoef(ra, rb)[0, 1]), float("nan")


def site_centroids(cfg, sites) -> dict:
    out = {}
    for sk in sites:
        bb = cfg.site(sk).bbox
        out[sk] = (0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]))   # (lon, lat)
    return out


def site_cyclone_kde(cfg, drive, sites) -> dict:
    """Wind-weighted IBTrACS track-KDE evaluated at each site centroid (mirrors the Module-3 cyclone
    component: same buffer box, WMO/USA wind weighting, and bandwidth)."""
    from ..process.raster import ensure_local
    from .. import artifacts as A
    out = {}
    centroids = site_centroids(cfg, sites)
    bw = cfg.raw["vulnerability"]["cyclone_bandwidth_km"]
    buf = cfg.raw["vulnerability"]["cyclone_buffer_km"] / 111.0
    for sk in sites:
        cx, cy = centroids[sk]
        basin = cfg.cyclone_basin(cfg.site(sk).country)
        ib = cfg.path("data") / "raw" / A.basename("ibtracs", basin=basin)
        try:
            if not ib.exists():
                ensure_local(drive, A.remote_rel("ibtracs", basin=basin), ib)
            df = pd.read_csv(ib, skiprows=[1], low_memory=False)
            df = df[pd.to_numeric(df["LAT"], errors="coerce").notna()]
            lon = pd.to_numeric(df["LON"]); lat = pd.to_numeric(df["LAT"])
            vmax = pd.to_numeric(df.get("WMO_WIND", df.get("USA_WIND")), errors="coerce").fillna(0)
            sel = lon.between(cx - buf, cx + buf) & lat.between(cy - buf, cy + buf)
            track = np.column_stack([lon[sel], lat[sel]])
            k = V.cyclone_kde(np.array([[cx, cy]]), track, vmax[sel].to_numpy(), bw)
            out[sk] = float(k[0])
        except Exception as e:  # noqa: BLE001
            log.warning("KDE for %s failed: %s", sk, e)
            out[sk] = np.nan
    return out


def sample_storm_at_sites(tif_path, centroids: dict) -> dict:
    """Sample the STORM return-period wind GeoTIFF (EPSG:4326) at each site centroid (lon, lat)."""
    import rasterio
    out = {}
    with rasterio.open(str(tif_path)) as src:
        nodata = src.nodata
        for sk, (lon, lat) in centroids.items():
            try:
                v = next(src.sample([(lon, lat)]))[0]
                out[sk] = np.nan if (nodata is not None and v == nodata) else float(v)
            except Exception:  # noqa: BLE001
                out[sk] = np.nan
    return out


def kde_vs_storm(kde: dict, storm: dict):
    """Per-site comparison table + Spearman rho/p over sites with both values finite."""
    sites = [s for s in kde if s in storm]
    df = pd.DataFrame({"site": sites,
                       "cyclone_kde": [kde[s] for s in sites],
                       "storm_rp_wind": [storm[s] for s in sites]})
    df["kde_rank"] = df["cyclone_kde"].rank(ascending=False)
    df["storm_rank"] = df["storm_rp_wind"].rank(ascending=False)
    ok = df["cyclone_kde"].notna() & df["storm_rp_wind"].notna()
    rho, p = (spearman(df.loc[ok, "cyclone_kde"], df.loc[ok, "storm_rp_wind"])
              if ok.sum() >= 3 else (float("nan"), float("nan")))
    return df.sort_values("kde_rank").reset_index(drop=True), rho, p


def run_validation(cfg, manifest, drive, sites=None, rp=None) -> dict:
    """Download the STORM RP surface if needed, compute KDE + STORM per site, correlate, write CSV."""
    from ..download.manual.storm import download_storm_rp
    sites = list(sites or cfg.sites)
    tif = download_storm_rp(cfg, rp=rp, drive=drive)
    centroids = site_centroids(cfg, sites)
    kde = site_cyclone_kde(cfg, drive, sites)
    storm = sample_storm_at_sites(tif, centroids)
    df, rho, p = kde_vs_storm(kde, storm)
    out = cfg.path("outputs"); out.mkdir(parents=True, exist_ok=True)
    csv = out / "cyclone_kde_vs_storm.csv"
    df.to_csv(csv, index=False)
    try:
        drive.push(csv, "outputs/cyclone_kde_vs_storm.csv")
    except Exception as e:  # noqa: BLE001
        log.warning("drive push failed (non-fatal): %s", e)
    log.info("cyclone KDE vs STORM: Spearman rho=%.3f (p=%.3f) over %d sites", rho, p, len(df))
    return {"spearman_rho": rho, "p_value": p, "n_sites": int(len(df)), "csv": str(csv)}

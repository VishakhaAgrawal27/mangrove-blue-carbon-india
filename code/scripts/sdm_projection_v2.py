#!/usr/bin/env python
"""O4 CORRECTION — relative-niche SLR-squeeze recomputed with two defects fixed.

Fixes, relative to sdm_pivot.py:
  (1) PROJECTION MODEL. sdm_pivot projects with the single best-AUC member refit on all data, but
      the manuscript defines an AUC-weighted ENSEMBLE (P_ens = sum(A_m P_m)/sum(A_m) over members
      with CV-AUC >= 0.7). Here `--proj ensemble` implements the equation as written.
  (2) RELATIVE SEA-LEVEL RISE. sdm_pivot hardcodes ONE set of RSLR values for every site
      (the Sundarbans basin value, which embeds the Sundarbans VLM of 5 mm/yr). Here
      `--rslr persite` rebuilds R_s = ocean_term(scenario) + VLM_site/1000 * dt, where the ocean
      term is recovered from the published anchors by removing the Sundarbans VLM contribution.

Reproduction discipline: `--proj best --rslr uniform` must reproduce sdm_pivot_<site>.json exactly.
Writes outputs/sdm/sdm_projection_v2_<site>.json. Never overwrites the original outputs.
"""
from __future__ import annotations
import argparse, glob, json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, rasterio, yaml
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from sdm_pivot import members, tss, boyce_index          # identical member defs + metrics

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
# published anchors (sdm_pivot.py / o4o5_bounds.py): scenario -> (R_s applied, years from 2020)
ANCHOR = {"ssp126_2050": (0.27, 30), "ssp245_2050": (0.23, 30),
          "ssp585_2050": (0.24, 30), "ssp585_2100": (0.80, 80)}
VLM_ANCHOR_SITE = "sundarbans"
ANCHOR_SOURCE = "published anchors (hard-coded)"
PERSITE = None                    # {site: {scenario: {year: R_s}}} when --rslr-persite-json is given
PERSITE_SOURCE = "basin ocean term + site VLM (published convention)"


def set_anchors(grid_json):
    """Replace the four anchor values with a basin grid file (scenario -> year -> R_s at the Sundarbans,
    e.g. outputs/sdm/rslr_grid_v3.json, the five-model median). Years-from-2020 are unchanged."""
    global ANCHOR_SOURCE
    g = json.loads(Path(grid_json).read_text())
    for key, (_, dt) in list(ANCHOR.items()):
        sc, yr = key.split("_")
        ANCHOR[key] = (float(g[sc][yr]), dt)
    ANCHOR_SOURCE = str(grid_json)

def site_vlm():
    y = yaml.safe_load(open(ROOT / "code/config/sites.yaml"))
    return {k: float(v["vlm_mm_per_yr"]) for k, v in y["sites"].items()}

def ocean_terms(vlm):
    """Recover the ocean-only term: anchor = ocean + VLM_sundarbans/1000*dt."""
    v = vlm[VLM_ANCHOR_SITE]
    return {s: round(r - (v / 1000.0) * dt, 6) for s, (r, dt) in ANCHOR.items()}

def set_persite(grid_json):
    """Per-site R_s read directly at the anchor (scenario, year), e.g. outputs/sdm/rslr_grid_owncell_v3.json
    (each site's own ocean cell + its VLM). Replaces the basin-ocean-plus-VLM reconstruction in 'persite' mode
    only; 'uniform' mode is untouched. Every site and every anchor must be present."""
    global PERSITE, PERSITE_SOURCE
    g = json.loads(Path(grid_json).read_text()); g.pop("_meta", None)
    miss = [(s, k) for s in g for k in ANCHOR if k.split("_")[1] not in g[s].get(k.split("_")[0], {})]
    if miss:
        raise SystemExit(f"{grid_json}: missing anchors {miss}")
    PERSITE = g; PERSITE_SOURCE = str(grid_json)

def rslr_for(site, mode, vlm, ocean):
    if mode == "uniform":
        return {s: r for s, (r, dt) in ANCHOR.items()}
    if PERSITE is not None:
        if site not in PERSITE:
            raise SystemExit(f"{site} not in per-site R_s grid {PERSITE_SOURCE}")
        return {s: float(PERSITE[site][s.split("_")[0]][s.split("_")[1]]) for s in ANCHOR}
    return {s: round(ocean[s] + (vlm[site] / 1000.0) * dt, 6) for s, (r, dt) in ANCHOR.items()}

def build(site, year, n, folds, blocks, seed=0):
    rng = np.random.default_rng(seed)
    with rasterio.open(ROOT / f"outputs/extent/extent_{site}_{year}.tif") as e:
        ext = e.read(1); prof = e.profile; H, W = ext.shape
    elev = np.full((H, W), np.nan, np.float32)
    with rasterio.open(ROOT / f"data/raw/fabdem_{site}.tif") as f:
        reproject(rasterio.band(f, 1), elev, dst_transform=prof["transform"], dst_crs=prof["crs"],
                  src_transform=f.transform, src_crs=f.crs, resampling=Resampling.bilinear)
    water = np.isfinite(elev) & (elev < 1.0)
    dist = ndimage.distance_transform_edt(~water).astype(np.float32)
    valid = np.isfinite(elev) & np.isfinite(ext) & (ext >= 0)
    pres = valid & (ext == 1); absc = valid & (ext == 0)
    def samp(m, k):
        i = np.flatnonzero(m); return i[rng.choice(len(i), min(k, len(i)), replace=False)]
    pi, ai = samp(pres, n), samp(absc, n)
    flat = np.concatenate([pi, ai]); rows, cols = np.unravel_index(flat, (H, W))
    y = np.concatenate([np.ones(len(pi)), np.zeros(len(ai))])
    feats = np.column_stack([elev.ravel()[flat], dist.ravel()[flat]])
    fold = ((rows * blocks // H) * blocks + (cols * blocks // W)) % folds
    return dict(ext=ext, elev=elev, dist=dist, valid=valid, feats=feats, y=y, fold=fold,
                prof=prof, rng=rng)

def cv_member_auc(feats, y, fold, folds):
    M = members(); res = {}
    for name, ctor in M.items():
        a = []
        for k in range(folds):
            te = fold == k; tr = ~te
            if len(np.unique(y[te])) < 2: continue
            try:
                m = ctor().fit(feats[tr], y[tr]); p = m.predict_proba(feats[te])[:, 1]
                a.append(roc_auc_score(y[te], p))
            except Exception: pass
        if a: res[name] = float(np.mean(a))
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True); ap.add_argument("--year", default="2025")
    ap.add_argument("--n", type=int, default=25000); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--write-rasters", action="store_true",
                    help="also write full-grid suitability/loss/carbon rasters for the "
                         "reported configuration (ensemble + per-site R_s)")
    ap.add_argument("--anchors-json", default=None,
                    help="basin R_s grid replacing the hard-coded anchors (default: published anchors)")
    ap.add_argument("--tag", default="v2", help="output tag: sdm_projection_<tag>_<site>.json, *_<tag>_* rasters")
    ap.add_argument("--carbon-tag", default="",
                    help="carbon raster tag: '' -> carbon_total_<site>_*.tif, 'v3' -> carbon_total_v3_<site>_*.tif")
    ap.add_argument("--rslr-persite-json", default=None,
                    help="per-site R_s grid read directly in 'persite' mode (e.g. rslr_grid_owncell_v3.json)")
    ap.add_argument("--params", default=None,
                    help="versioned parameters (code/config/params_v4.yaml): VLM record and pixel area; "
                         "omitted -> sites.yaml VLM and the legacy pixel area")
    a = ap.parse_args()
    from mangrove import params as PM
    P = PM.load(a.params)
    if a.anchors_json:
        set_anchors(a.anchors_json)
    if a.rslr_persite_json:
        set_persite(a.rslr_persite_json)
    vlm = {s: P.vlm(s) for s in P.sites} if P else site_vlm(); ocean = ocean_terms(vlm)
    D = build(a.site, a.year, a.n, a.folds, a.blocks)
    aucs = cv_member_auc(D["feats"], D["y"], D["fold"], a.folds)
    keep = {k: v for k, v in aucs.items() if v >= 0.7}
    M = members()
    print(f"[{a.site}] VLM={vlm[a.site]} mm/yr | members>=0.7: "
          + ", ".join(f"{k}={v:.3f}" for k, v in sorted(keep.items(), key=lambda x: -x[1])), flush=True)
    gi = np.flatnonzero(D["valid"])
    if len(gi) > 2_000_000: gi = gi[D["rng"].choice(len(gi), 2_000_000, replace=False)]
    Eg = D["elev"].ravel()[gi]; Dg = D["dist"].ravel()[gi]; isM = D["ext"].ravel()[gi] == 1
    pr = D["prof"]; px_ha = P.px_ha(pr) if P else (abs(pr["transform"].a) * 111320) * (abs(pr["transform"].e) * 111320) / 1e4
    best = max(keep, key=keep.get) if keep else "RF"
    fits = {k: M[k]().fit(D["feats"], D["y"]) for k in keep}
    combos = {"best": [(best, fits[best], 1.0)],
              "ensemble": [(k, fits[k], keep[k]) for k in keep]}
    out = {"site": a.site, "vlm_mm_yr": vlm[a.site], "ocean_term_m": ocean,
           "members_kept": keep, "best_member": best, "px_ha": px_ha, "modes": {}}
    for pmode, fitted in combos.items():
        def prob(shift, fitted=fitted):
            X = np.column_stack([Eg - shift, Dg]); num = np.zeros(len(X)); den = 0.0
            for _, mdl, w in fitted:
                num += w * mdl.predict_proba(X)[:, 1]; den += w
            return num / den
        cur = prob(0.0) >= 0.5; base = int((cur & isM).sum())
        for rmode in ("uniform", "persite"):
            R = rslr_for(a.site, rmode, vlm, ocean); tag = f"{pmode}_{rmode}"
            rec = {"rslr_used_m": R, "current_suitable_ha": float(cur.sum() * px_ha), "projection": {}}
            for s, r in R.items():
                fut = prob(r) >= 0.5; dr = int((cur & isM & ~fut).sum())
                rec["projection"][s] = dict(rslr=r,
                    net_pct=float(100 * (fut.sum() - cur.sum()) / max(cur.sum(), 1)),
                    drowned_pct=float(100 * dr / max(base, 1)), drowned_px=dr, base_px=base)
            out["modes"][tag] = rec
            p21 = rec["projection"]["ssp585_2100"]
            print(f"  {tag:18s} R_s(2100)={R['ssp585_2100']:.3f}  net2100={p21['net_pct']:+7.2f}%  drowned2100={p21['drowned_pct']:6.2f}%", flush=True)
    if a.write_rasters:
        # Full-grid rasters for the REPORTED configuration only (ensemble members, per-site R_s),
        # so the maps cannot disagree with the tables. Predicted in blocks: the largest grid is
        # ~159 Mpx and the ensemble is six models.
        import rasterio as _rio
        R = rslr_for(a.site, "persite", vlm, ocean)["ssp585_2100"]
        fitted = combos["ensemble"]
        H, W = D["ext"].shape
        prof2 = dict(pr); prof2.update(dtype="float32", count=1, compress="deflate", nodata=np.nan)
        vflat = D["valid"].ravel()
        Eall = D["elev"].ravel(); Dall = D["dist"].ravel()
        def full_prob(shift):
            o = np.full(H * W, np.nan, np.float32)
            idx = np.flatnonzero(vflat)
            for k in range(0, len(idx), 4_000_000):
                c = idx[k:k + 4_000_000]
                X = np.column_stack([Eall[c] - shift, Dall[c]])
                num = np.zeros(len(X)); den = 0.0
                for _, mdl, w in fitted:
                    num += w * mdl.predict_proba(X)[:, 1]; den += w
                o[c] = (num / den).astype(np.float32)
            return o.reshape(H, W)
        cur_r = full_prob(0.0); fut_r = full_prob(R)
        lost = (cur_r >= 0.5) & (fut_r < 0.5) & (D["ext"] == 1)
        od2 = ROOT / "outputs/projections_sdm"; od2.mkdir(parents=True, exist_ok=True)
        def _w(name, arr):
            with _rio.open(od2 / name, "w", **prof2) as d:
                d.write(arr.astype(np.float32), 1)
            print(f"  raster -> outputs/projections_sdm/{name}", flush=True)
        _w(f"suit_current_{a.tag}_{a.site}.tif", cur_r)
        _w(f"loss_{a.tag}_{a.site}_ssp585_2100.tif", lost.astype(np.float32))
        ctag = f"{a.carbon_tag}_" if a.carbon_tag else ""
        cfs = sorted(glob.glob(str(ROOT / f"outputs/carbon/carbon_total_{ctag}{a.site}_*.tif")))
        if not cfs:
            raise SystemExit(f"no carbon_total_{ctag}{a.site}_*.tif -- refusing to write a carbon map without carbon")
        if cfs:
            cden = np.full((H, W), np.nan, np.float32)
            with _rio.open(cfs[-1]) as c:
                if (P and P.same_grid_read == "direct" and c.transform == pr["transform"] and c.crs == pr["crs"]
                        and (c.height, c.width) == (H, W)):          # F-088: no bilinear edge loss on the same grid
                    cden = c.read(1).astype(np.float32)
                else:
                    reproject(_rio.band(c, 1), cden, dst_transform=pr["transform"], dst_crs=pr["crs"],
                              src_transform=c.transform, src_crs=c.crs, resampling=Resampling.bilinear)
            _w(f"carbon_at_risk_{a.tag}_{a.site}_ssp585_2100.tif", np.where(lost, cden, np.nan))
        # The raster must reproduce the summary the tables are built from. Both sides must be
        # full-grid: the summary's base_px is counted on the 2M subsample, so dividing a full-grid
        # loss count by it gives a meaningless ratio (it read 898% before this was fixed).
        rep = out["modes"]["ensemble_persite"]["projection"]["ssp585_2100"]
        base_full = int(((cur_r >= 0.5) & (D["ext"] == 1)).sum())
        rp = 100.0 * int(lost.sum()) / max(base_full, 1)
        d = abs(rp - rep["drowned_pct"])
        print(f"  RASTER CHECK drowned%: table={rep['drowned_pct']:.2f} raster={rp:.2f} "
              f"diff={d:.2f}pp {'OK' if d < 0.5 else 'MISMATCH'}", flush=True)
        if d >= 0.5:
            raise SystemExit(f"raster/table mismatch at {a.site}: {rp:.2f} vs {rep['drowned_pct']:.2f}")

    od = ROOT / "outputs/sdm"; od.mkdir(parents=True, exist_ok=True)
    out["anchors_source"] = ANCHOR_SOURCE; out["rslr_persite_source"] = PERSITE_SOURCE; out["carbon_tag"] = a.carbon_tag
    if P:
        out["params"] = {"path": a.params, "version": P.version, "pixel_area": P.pixel_area}
    (od / f"sdm_projection_{a.tag}_{a.site}.json").write_text(json.dumps(out, indent=2))
    print(f"  saved -> outputs/sdm/sdm_projection_{a.tag}_{a.site}.json", flush=True)

if __name__ == "__main__":
    main()

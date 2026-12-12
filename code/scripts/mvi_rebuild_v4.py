#!/usr/bin/env python
"""Rebuild the vulnerability-index products that slr_rescore_v3.py does not cover, with a re-derived SLR component
(P41, paper step). slr_rescore_v3.py rescored every AUC; the paper also quotes:

  five-component supervised coefficients   mvi_longwindow_validate.main (5 sites)  -> outputs/sdm/mvi_longwindow.json
  six-component coefficients, site means    mvi_add_salinity.main                   -> outputs/sdm/mvi_rebuild6.json
  six-component equal-weight maps (Fig. 4)  mvi_add_salinity.main                   -> mvi_equal6_<site>.tif

Both are re-run through their own functions and steps, with only the SLR band substituted. PARITY FIRST: with the
published SLR component the coefficients, site means and equal-weight maps must equal the published files exactly
(same NaN masks, max |diff| = 0), or nothing is written. Then outputs/vulnerability/mvi_slr_<tag>_<site>.tif is
swapped in and the results go to outputs/sdm/mvi_rebuild6_<tag>.json and mvi_{equal6,supervised6}_<tag>_<site>.tif.
No published file is written.

  python code/scripts/mvi_rebuild_v4.py --tag v4
"""
from __future__ import annotations
import argparse, json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import numpy as np, rasterio
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import mvi_longwindow_validate as V
import mvi_add_salinity as AS

ROOT = V.ROOT
VUL = ROOT / "outputs/vulnerability"
SLR = V.COMPS.index("slr")
FIVE = [s for s in V.SITES if s != "muthupet"]          # mvi_longwindow.json: n = 125,000 = 5 x 25,000


def site_pixels(site, rng, slr_tag=None, n=25000):
    """V.site_pixels with the SLR band optionally read from mvi_slr_<tag>_<site>.tif (identical otherwise)."""
    g96 = ROOT / f"data/raw/gmw_{site}_1996.tif"; g20 = ROOT / f"data/raw/gmw_{site}_2020.tif"
    comps = [VUL / f"mvi_{c}_{site}.tif" for c in V.COMPS]
    if not (g96.exists() and g20.exists() and all(f.exists() for f in comps)):
        return None
    C0, prof = V._read(comps[0])
    C = np.stack([V._read(f)[0].astype(float) for f in comps])
    if slr_tag:
        alt = V._read(VUL / f"mvi_slr_{slr_tag}_{site}.tif")[0].astype(float)
        if not np.array_equal(np.isfinite(C[SLR]), np.isfinite(alt)):
            raise SystemExit(f"{site}: mvi_slr_{slr_tag} has a different finite mask -> samples would differ")
        C[SLR] = alt
    m96 = V._on_grid(g96, prof); m20 = V._on_grid(g20, prof)
    man96 = np.nan_to_num(m96) > 0.5
    man20 = np.nan_to_num(m20) > 0.5
    base = man96 & np.all(np.isfinite(C), 0)
    loss = base & (~man20)
    if loss.sum() < 50 or (base & man20).sum() < 50:
        return None
    idx = np.flatnonzero(base)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    H, W = base.shape; r, c = np.unravel_index(idx, (H, W))
    return C.reshape(5, -1)[:, idx].T, loss.ravel()[idx].astype(int), r, c


def five_coef(slr_tag):
    """mvi_longwindow_validate.main, sites FIVE: the full-sample supervised standardised coefficients."""
    rng = np.random.default_rng(0); Xs, ys = [], []
    for s in FIVE:
        out = site_pixels(s, rng, slr_tag)
        if out is None:
            continue
        X, y, r, c = out; Xs.append(X); ys.append(y)
    X = np.vstack(Xs); y = np.concatenate(ys)
    sup = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced")).fit(X, y)
    return dict(zip(V.COMPS, sup.named_steps["logisticregression"].coef_[0].tolist())), int(len(y))


def six(slr_tag):
    """mvi_add_salinity.main steps 1-3 without writing: SI normalisation, 6-component supervised fit on the five
    training sites, then the equal-weight and supervised maps and their site means."""
    grids = {}; pool = []
    for s in AS.SITES:
        prof = rasterio.open(VUL / f"mvi_{V.COMPS[0]}_{s}.tif").profile
        si = AS.si_on_grid(s, prof); grids[s] = (si, prof); pool.append(si[np.isfinite(si)])
    pv = np.concatenate(pool); lo, hi = np.nanpercentile(pv, 2), np.nanpercentile(pv, 98)
    rng = np.random.default_rng(0); Xs, ys = [], []
    for s in AS.TRAIN:
        out = site_pixels(s, rng, slr_tag)
        if out is None:
            continue
        X, y, r, c = out
        prof = rasterio.open(VUL / f"mvi_{V.COMPS[0]}_{s}.tif").profile
        sn = np.clip((grids[s][0] - lo) / (hi - lo + 1e-9), 0, 1)
        v = sn.ravel()[r * prof["width"] + c]
        Xs.append(np.column_stack([X, np.nan_to_num(v)])); ys.append(y)
    X = np.vstack(Xs); y = np.concatenate(ys)
    sup = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, class_weight="balanced")).fit(X, y)
    coef = dict(zip(AS.COMPS6, sup.named_steps["logisticregression"].coef_[0].tolist()))
    maps, means = {}, {}
    for s in AS.SITES:
        prof = rasterio.open(VUL / f"mvi_{V.COMPS[0]}_{s}.tif").profile
        C = [rasterio.open(VUL / f"mvi_{c}_{s}.tif").read(1).astype("float32") for c in V.COMPS]
        if slr_tag:
            alt = rasterio.open(VUL / f"mvi_slr_{slr_tag}_{s}.tif").read(1).astype("float32")
            if not np.array_equal(np.isfinite(C[SLR]), np.isfinite(alt)):
                raise SystemExit(f"{s}: mvi_slr_{slr_tag} has a different finite mask")
            C[SLR] = alt
        sn = np.clip((grids[s][0] - lo) / (hi - lo + 1e-9), 0, 1).astype("float32")
        C6 = np.stack(C + [sn]); valid = np.all(np.isfinite(C6), 0)
        eq = np.where(valid, np.nanmean(C6, 0), np.nan).astype("float32")
        flat = C6.reshape(6, -1).T; p = np.full(flat.shape[0], np.nan, "float32"); vm = valid.ravel()
        p[vm] = sup.predict_proba(flat[vm])[:, 1].astype("float32")
        maps[s] = (eq, p.reshape(C6.shape[1], C6.shape[2]), prof)
        means[s] = {"equal6_mean": float(np.nanmean(eq)), "supervised6_mean": float(np.nanmean(p))}
        print(f"  {s:13s}: equal6 {means[s]['equal6_mean']:.6f} supervised6 {means[s]['supervised6_mean']:.6f}", flush=True)
    return coef, means, maps, (float(lo), float(hi))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    tag = ap.parse_args().tag
    # ---- parity with the published files
    pub5 = json.loads((ROOT / "outputs/sdm/mvi_longwindow.json").read_text())["supervised_stdcoef"]
    pub6 = json.loads((ROOT / "outputs/sdm/mvi_rebuild6.json").read_text())
    # Coefficients: tolerance 1e-12. Amended after job 48070 measured a 1e-15 difference in the last digits (BLAS
    # summation order); the site means and maps computed from the same fits were exact.
    TOL = 1e-12
    c5, n5 = five_coef(None)
    assert n5 == 125000, n5
    d5 = max(abs(c5[k] - pub5[k]) for k in pub5)
    bad = {k: (c5[k], pub5[k]) for k in pub5 if abs(c5[k] - pub5[k]) > TOL}
    print(f"PARITY five-component coefficients: max |diff| {d5:.1e}", "PASS" if not bad else f"FAIL {bad}", flush=True)
    c6, m6, maps, lohi = six(None)
    d6 = max(abs(c6[k] - pub6["supervised_stdcoef"][k]) for k in c6)
    bad6 = {k: (c6[k], pub6["supervised_stdcoef"][k]) for k in c6 if abs(c6[k] - pub6["supervised_stdcoef"][k]) > TOL}
    print(f"PARITY six-component coefficients: max |diff| {d6:.1e}")
    badm = {s: (m6[s], pub6["sites"][s]) for s in m6 if m6[s] != pub6["sites"][s]}
    badn = lohi != (pub6["si_norm"]["lo_p2"], pub6["si_norm"]["hi_p98"])
    print("PARITY six-component coefficients:", "PASS" if not bad6 else f"FAIL {bad6}")
    print("PARITY site means:", "EXACT" if not badm else f"FAIL {badm}")
    print("PARITY SI normalisation:", "EXACT" if not badn else f"FAIL {lohi}")
    badr = []
    for s, (eq, _, _) in maps.items():
        with rasterio.open(VUL / f"mvi_equal6_{s}.tif") as d:
            ref = d.read(1)
        same_mask = np.array_equal(np.isfinite(ref), np.isfinite(eq))
        dmax = float(np.nanmax(np.abs(ref - eq))) if same_mask else float("inf")
        print(f"PARITY mvi_equal6_{s}: mask {'equal' if same_mask else 'DIFFERENT'}, max |diff| {dmax}")
        if not same_mask or dmax != 0.0:
            badr.append(s)
    if bad or bad6 or badm or badn or badr:
        raise SystemExit("PARITY FAIL -- nothing written")
    del maps
    # ---- re-derived SLR component
    c5t, _ = five_coef(tag)
    c6t, m6t, mapst, lohit = six(tag)
    assert lohit == lohi                                   # salinity normalisation does not depend on SLR
    prof_w = lambda prof: {**prof, "count": 1, "dtype": "float32", "compress": "deflate", "predictor": 3, "tiled": True}
    for s, (eq, sup, prof) in mapst.items():
        for name, arr in (("equal6", eq), ("supervised6", sup)):
            with rasterio.open(VUL / f"mvi_{name}_{tag}_{s}.tif", "w", **prof_w(prof)) as d:
                d.write(arr.astype("float32"), 1)
    out = {"doc": __doc__.split("\n\n")[0], "tag": tag, "slr_component": f"outputs/vulnerability/mvi_slr_{tag}_<site>.tif",
           "parity": f"site means, SI normalisation and equal6 maps exact; coefficients within {TOL:g} "
                     f"(max |diff| five {d5:.1e}, six {d6:.1e})",
           "five_component_supervised_stdcoef": c5t, "five_component_published": pub5,
           "components": AS.COMPS6, "supervised_stdcoef": c6t, "supervised_stdcoef_published": pub6["supervised_stdcoef"],
           "si_norm": pub6["si_norm"], "sites": m6t, "sites_published": pub6["sites"]}
    (ROOT / f"outputs/sdm/mvi_rebuild6_{tag}.json").write_text(json.dumps(out, indent=2))
    for k in V.COMPS:
        print(f"five  {k:13s} {pub5[k]:.4f} -> {c5t[k]:.4f}")
    for k in AS.COMPS6:
        print(f"six   {k:13s} {pub6['supervised_stdcoef'][k]:.4f} -> {c6t[k]:.4f}")
    print(f"saved -> outputs/sdm/mvi_rebuild6_{tag}.json ; mvi_{{equal6,supervised6}}_{tag}_<site>.tif")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Rescore every published vulnerability-index number with the corrected SLR component (P39 step C3).

The SLR component changes only through h_max (slr_component_v3.py: old vs fixed CMIP6 extraction); every other
component is untouched. Each published computation is re-run through its OWN functions (imported, never
re-implemented, never allowed to write its published file), first with the published components (parity),
then with outputs/vulnerability/mvi_slr_v3_<site>.tif swapped in:

  multi-window  mvi_multiwindow.eval_windows   -> Table 4 rows D-E, Table B2 lower block, Figure 4
  LOCO          mvi_loco.build_window/loco_for_window -> Table B2 upper block (component analysis)
  long window   mvi_longwindow_validate sampler/scorer -> Table 4 rows A (5 sites, 5 comps) and B (6 sites)
  salinity row  salinity_s2_test.run("SI") logic (long-window sampler + per-site-normalised S2 SI) -> row C

Writes outputs/sdm/slr_rescore_v3.json only. `--tag v4` swaps in mvi_slr_v4_<site>.tif (slr_component_v4.py) and writes
outputs/sdm/slr_rescore_v4.json with "v4" keys; without --tag the behaviour is unchanged.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import mvi_multiwindow as MW
import mvi_loco as L
import mvi_longwindow_validate as V

TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "v3"
SLR = MW.COMPS6.index("slr")
assert SLR == L.COMPS6.index("slr") == V.COMPS.index("slr") == 1


def v3_layer(site):
    return V._read(ROOT / f"outputs/vulnerability/mvi_slr_{TAG}_{site}.tif")[0].astype(float)


def multiwindow(cache):
    rng = np.random.default_rng(0)
    return {"cumulative_from_1996": MW.eval_windows(MW.CUMULATIVE, cache, rng),
            "consecutive": MW.eval_windows(MW.CONSECUTIVE, cache, rng)}


def loco(cache):
    rng = np.random.default_rng(0); windows = {}
    for (y0, y1) in L.CUMULATIVE:
        w = L.build_window(y0, y1, cache, rng=rng)
        windows[f"{y0}-{y1}"] = L.loco_for_window(*w)
    summ = {}
    for c in L.COMPS6:
        ds = [windows[w]["components"][c]["delta_supervised"] for w in windows]
        de = [windows[w]["components"][c]["delta_equal"] for w in windows]
        ss = [windows[w]["components"][c]["single_supervised_auc"] for w in windows]
        summ[c] = {"mean_delta_supervised": round(float(np.mean(ds)), 3),
                   "min_delta_supervised": round(float(np.min(ds)), 3),
                   "max_delta_supervised": round(float(np.max(ds)), 3),
                   "mean_delta_equal": round(float(np.mean(de)), 3),
                   "mean_single_supervised_auc": round(float(np.mean(ss)), 3)}
    return {"per_window": windows, "summary_across_windows": summ}


def lw_site_pixels(site, rng, slr=None, n=25000):
    """V.site_pixels with the SLR band optionally substituted (as sensitivity_leakage_config_a.py does)."""
    g96 = ROOT / f"data/raw/gmw_{site}_1996.tif"; g20 = ROOT / f"data/raw/gmw_{site}_2020.tif"
    comps = [ROOT / f"outputs/vulnerability/mvi_{c}_{site}.tif" for c in V.COMPS]
    C0, prof = V._read(comps[0])
    C = np.stack([V._read(f)[0].astype(float) for f in comps])
    if slr is not None:
        if not np.array_equal(np.isfinite(C[SLR]), np.isfinite(slr)):
            raise SystemExit(f"{site}: v3 SLR layer has a different finite mask -> samples would differ")
        C[SLR] = slr
    m96 = V._on_grid(g96, prof); m20 = V._on_grid(g20, prof)
    man96 = np.nan_to_num(m96) > 0.5; man20 = np.nan_to_num(m20) > 0.5
    base = man96 & np.all(np.isfinite(C), 0); loss = base & (~man20)
    if loss.sum() < 50 or (base & man20).sum() < 50:
        return None
    idx = np.flatnonzero(base)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    H, W = base.shape; r, c = np.unravel_index(idx, (H, W))
    return C.reshape(5, -1)[:, idx].T, loss.ravel()[idx].astype(int), r, c, prof


def _s2_si(site):
    """salinity_s2_test.indices(site)["SI"] and its source profile, copied verbatim: that script calls main() at
    import time (no __main__ guard) and would overwrite outputs/sdm/salinity_s2_test.json if imported."""
    import rasterio
    f = ROOT / f"data/raw/salinity_s2_{site}.tif"
    if not f.exists():
        return None, None
    with rasterio.open(f) as d:
        a = d.read().astype("float32"); prof = d.profile     # bands: B3, B4, B8, B11, B12
    return np.sqrt(np.clip(a[1] * a[0], 0, None)), prof


def _on_mvi_grid(arr, src_prof, mvi_prof):
    """salinity_s2_test.on_mvi_grid, copied verbatim (see _s2_si)."""
    from rasterio.warp import reproject, Resampling
    dst = np.full((mvi_prof["height"], mvi_prof["width"]), np.nan, np.float32)
    reproject(arr, dst, src_transform=src_prof["transform"], src_crs=src_prof["crs"],
              dst_transform=mvi_prof["transform"], dst_crs=mvi_prof["crs"], resampling=Resampling.average)
    return dst


def longwindow(sites, use_v3, with_si=False):
    rng = np.random.default_rng(0); Xs, ys, blk = [], [], []
    for i, s in enumerate(sites):
        out = lw_site_pixels(s, rng, slr=v3_layer(s) if use_v3 else None)
        if out is None:
            continue
        X, y, r, c, prof = out
        if with_si:
            si, sp = _s2_si(s)
            if si is None:
                continue
            lay = _on_mvi_grid(si, sp, prof)
            v = lay.ravel()[r * prof["width"] + c]
            lo, hi = np.nanmin(lay), np.nanmax(lay); v = np.nan_to_num((v - lo) / ((hi - lo) + 1e-9))
            X = np.column_stack([X, v])
        Xs.append(X); ys.append(y); blk.append((r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i)
    X = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
    k = X.shape[1]
    return {"equal": round(V.cv_auc(X, y, fold, weights=np.ones(k) / k), 3),
            "supervised": round(V.cv_auc(X, y, fold, supervised=True), 3), "n": int(len(y))}


def main():
    out = {"doc": __doc__.split("\n\n")[0]}
    five = [s for s in V.SITES if s != "muthupet"]
    # ---- long window rows A, B, C: parity then v3
    pub = {"A": (0.713, 0.713), "B": (0.510, 0.758), "C": (0.583, 0.857)}
    cfg = {"A": (five, False), "B": (V.SITES, False), "C": (V.SITES, True)}
    out["table4_rows_ABC"] = {}
    for k, (sites, si) in cfg.items():
        p = longwindow(sites, False, si)
        if abs(p["equal"] - pub[k][0]) > 0.001 or abs(p["supervised"] - pub[k][1]) > 0.001:
            raise SystemExit(f"row {k} PARITY FAIL: {p} vs published {pub[k]}")
        v = longwindow(sites, True, si)
        out["table4_rows_ABC"][k] = {"published": p, TAG: v,
                                     "delta": {m: round(v[m] - p[m], 3) for m in ("equal", "supervised")}}
        print("row", k, out["table4_rows_ABC"][k], flush=True)
    # ---- multi-window and LOCO share one component cache
    cache = MW.load_components()
    mw0 = multiwindow(cache)
    ref = json.loads((ROOT / "outputs/sdm/mvi_multiwindow.json").read_text())
    for blkk in mw0:
        for w, r in mw0[blkk].items():
            for m in ("auc6_equal", "auc6_supervised_cv", "auc5_equal"):
                if abs(r[m] - ref[blkk][w][m]) > 0.001:
                    raise SystemExit(f"multi-window PARITY FAIL {blkk} {w} {m}: {r[m]} vs {ref[blkk][w][m]}")
    lo0 = loco(cache)
    lref = json.loads((ROOT / "outputs/sdm/mvi_loco.json").read_text())["summary_across_windows"]
    for c in L.COMPS6:
        for m, v in lo0["summary_across_windows"][c].items():
            if abs(v - lref[c][m]) > 0.001:
                raise SystemExit(f"LOCO PARITY FAIL {c} {m}: {v} vs {lref[c][m]}")
    print("PARITY OK: rows A-C, mvi_multiwindow.json (8 windows), mvi_loco.json summary", flush=True)
    for s, (C6, _) in cache.items():
        lay = v3_layer(s)
        if not np.array_equal(np.isfinite(C6[SLR]), np.isfinite(lay)):
            raise SystemExit(f"{s}: v3 SLR finite mask differs")
        C6[SLR] = lay
    mw1 = multiwindow(cache); lo1 = loco(cache)
    dmw = {b: {w: {m: round(mw1[b][w][m] - mw0[b][w][m], 3) for m in ("auc6_equal", "auc6_supervised_cv", "auc5_equal")}
               for w in mw0[b]} for b in mw0}
    dlo = {c: {m: round(lo1["summary_across_windows"][c][m] - lo0["summary_across_windows"][c][m], 3)
               for m in lo0["summary_across_windows"][c]} for c in L.COMPS6}
    out.update({"multiwindow_published": mw0, f"multiwindow_{TAG}": mw1, "multiwindow_delta": dmw,
                "loco_published_summary": lo0["summary_across_windows"], f"loco_{TAG}_summary": lo1["summary_across_windows"],
                "loco_delta": dlo})
    allv = [abs(x) for b in dmw.values() for w in b.values() for x in w.values()] + \
           [abs(x) for c in dlo.values() for x in c.values()] + \
           [abs(x) for r in out["table4_rows_ABC"].values() for x in r["delta"].values()]
    out["max_abs_change"] = max(allv)
    (ROOT / f"outputs/sdm/slr_rescore_{TAG}.json").write_text(json.dumps(out, indent=2))
    print("max |change| across every rescored number:", out["max_abs_change"])
    print(f"saved -> outputs/sdm/slr_rescore_{TAG}.json")


if __name__ == "__main__":
    main()

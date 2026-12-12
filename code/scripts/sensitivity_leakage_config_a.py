#!/usr/bin/env python
"""Bound the temporal overlap for the FIVE-component formulations (Table 4 rows A and B).

sensitivity_leakage_compare.py bounded the six-component index, where salinity dominates and the
sensitivity component carries a standardised supervised weight of only 0.05. But the published
headline AUC of 0.713 (row A: five sites with Muthupet excluded, five components, no salinity) is a
formulation in which sensitivity carries 0.35 -- the SECOND-LARGEST weight. That is where post-outcome
information in the sensitivity trend could inflate skill most, so it has to be tested directly.

This drives mvi_longwindow_validate.py's own sampler and scorer (imported, not re-implemented) with
the sensitivity band swapped, holding the random stream, the sampled pixels and the folds fixed.
Each configuration must first reproduce its published value (parity) before its restricted variant
is trusted.

mvi_longwindow_validate.main() WRITES outputs/sdm/mvi_longwindow.json, the published file. This
script never calls main() and never writes that file.

ADDITIVE: writes outputs/sdm/sensitivity_leakage_config_ab.json only.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import mvi_longwindow_validate as V                     # published sampler + scorer, reused verbatim

SENS = V.COMPS.index("sensitivity")
PUBLISHED = {"A": {"equal": 0.713, "supervised": 0.713},    # P27 row A
             "B": {"equal": 0.510, "supervised": 0.758}}    # P27 row B
CONFIGS = {"A": [s for s in V.SITES if s != "muthupet"],   # five sites, Muthupet excluded
           "B": list(V.SITES)}                              # all six


def pre2020_layer(site, lo, hi):
    a, _ = V._read(ROOT / f"outputs/vulnerability/mvi_sensitivity_pre2020_{site}.tif")
    return ((a - lo) / (hi - lo)).astype(float)


def site_pixels(site, rng, sens=None, n=25000):
    """V.site_pixels, identical except that the sensitivity band can be substituted. Written out
    rather than patched so the substitution is explicit; every other line matches the original."""
    ed = ROOT / "outputs"
    g96 = ROOT / f"data/raw/gmw_{site}_1996.tif"; g20 = ROOT / f"data/raw/gmw_{site}_2020.tif"
    comps = [ed / f"vulnerability/mvi_{c}_{site}.tif" for c in V.COMPS]
    if not (g96.exists() and g20.exists() and all(f.exists() for f in comps)):
        return None
    C0, prof = V._read(comps[0])
    C = np.stack([V._read(f)[0].astype(float) for f in comps])
    if sens is not None:
        if not np.array_equal(np.isfinite(C[SENS]), np.isfinite(sens)):
            raise SystemExit(f"{site}: restricted layer's finite mask differs -> samples would differ")
        C[SENS] = sens
    m96 = V._on_grid(g96, prof); m20 = V._on_grid(g20, prof)
    man96 = np.nan_to_num(m96) > 0.5; man20 = np.nan_to_num(m20) > 0.5
    base = man96 & np.all(np.isfinite(C), 0)
    loss = base & (~man20)
    if loss.sum() < 50 or (base & man20).sum() < 50:
        return None
    idx = np.flatnonzero(base)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    H, W = base.shape; r, c = np.unravel_index(idx, (H, W))
    return C.reshape(5, -1)[:, idx].T, loss.ravel()[idx].astype(int), r, c


def evaluate(sites, pre=None):
    """Mirror V.main(): one rng for the whole pass, sites in order, the same block construction."""
    rng = np.random.default_rng(0)
    Xs, ys, blk = [], [], []
    for i, s in enumerate(sites):
        out = site_pixels(s, rng, sens=None if pre is None else pre[s])
        if out is None:
            continue
        X, y, r, c = out
        Xs.append(X); ys.append(y)
        blk.append((r * 3 // (r.max() + 1)) * 3 + (c * 3 // (c.max() + 1)) + 100 * i)
    X = np.vstack(Xs); y = np.concatenate(ys); fold = np.concatenate(blk) % 5
    return {"equal": round(V.cv_auc(X, y, fold, weights=np.ones(5) / 5), 4),
            "supervised": round(V.cv_auc(X, y, fold, supervised=True), 4),
            "n": int(len(y)), "loss_rate": round(float(y.mean()), 5)}


def main():
    # normalise the restricted layer over the pooled pixels of all six sites, as module3 does
    raw = {s: V._read(ROOT / f"outputs/vulnerability/mvi_sensitivity_pre2020_{s}.tif")[0]
           for s in V.SITES}
    fin = np.concatenate([a[np.isfinite(a)] for a in raw.values()])
    lo, hi = float(fin.min()), float(fin.max()); del raw, fin
    pre = {s: pre2020_layer(s, lo, hi) for s in V.SITES}

    out = {"why": "bounds the temporal overlap for the five-component formulations, where the "
                  "sensitivity component carries its largest weight (0.35 in row A)",
           "configs": {}}
    for name, sites in CONFIGS.items():
        print(f"\n=== config {name}: {len(sites)} sites, five components ===")
        a = evaluate(sites)
        pub = PUBLISHED[name]
        ok = abs(a["equal"] - pub["equal"]) <= 0.002 and abs(a["supervised"] - pub["supervised"]) <= 0.002
        print(f"  published sensitivity : equal {a['equal']:.3f}  supervised {a['supervised']:.3f}  "
              f"n={a['n']}  (expected {pub['equal']:.3f} / {pub['supervised']:.3f})")
        if not ok:
            raise SystemExit(f"config {name}: PARITY FAIL -- cannot attribute a difference to the layer")
        print("  PARITY OK")
        b = evaluate(sites, pre)
        d = {"equal": round(b["equal"] - a["equal"], 4), "supervised": round(b["supervised"] - a["supervised"], 4)}
        print(f"  2000-2020 sensitivity : equal {b['equal']:.3f}  supervised {b['supervised']:.3f}")
        print(f"  change                : equal {d['equal']:+.4f}  supervised {d['supervised']:+.4f}")
        out["configs"][name] = {"sites": sites, "published_2000_2025": a,
                                "restricted_2000_2020": b, "delta": d}
    (ROOT / "outputs/sdm/sensitivity_leakage_config_ab.json").write_text(json.dumps(out, indent=2))
    print("\nsaved -> outputs/sdm/sensitivity_leakage_config_ab.json  (mvi_longwindow.json untouched)")


if __name__ == "__main__":
    main()

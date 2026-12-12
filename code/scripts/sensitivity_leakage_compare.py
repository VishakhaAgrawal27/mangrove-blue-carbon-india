#!/usr/bin/env python
"""Quantify the optimism from the temporal overlap in the ecological-sensitivity component.

Re-runs the vulnerability-index validation twice with IDENTICAL folds, sampling and seed:
  (a) the sensitivity component as published (Theil-Sen trend 2000-2025)
  (b) the same component rebuilt on 2000-2020 only (sensitivity_pre2020.py), i.e. with no years
      after the end of the 1996-2020 validation window
Everything else is held fixed, so any change in AUC is attributable to the post-outcome years alone.

The scoring functions are imported from mvi_loco.py rather than re-implemented, so this measures
the published procedure, not a look-alike. A parity check first confirms that configuration (a)
reproduces the stored baseline exactly before (b) is trusted.

The pre-2020 layer is normalised the way module3 normalises every component -- min-max over the
pixels pooled across all sites, using its OWN range -- since the question is what the pipeline would
have produced had it never seen the post-2020 years. (Both scorers are also scale-invariant, so this
choice cannot move the AUC; it keeps the stored rasters comparable to the originals.)

ADDITIVE: writes outputs/sdm/sensitivity_leakage_compare.json only.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import mvi_loco as L                                     # the published validation, reused verbatim

SENS = L.COMPS6.index("sensitivity")
WINDOWS = L.CUMULATIVE          # the published windows, in the published order


def pre2020_normalised(cache):
    """Globally normalise the raw pre-2020 slopes exactly as module3 does (pooled min/max)."""
    raw = {}
    for s in cache:
        f = ROOT / f"outputs/vulnerability/mvi_sensitivity_pre2020_{s}.tif"
        if not f.exists():
            raise SystemExit(f"missing {f.name} -- run sensitivity_pre2020.py for every site first")
        raw[s], _ = L._read(f)
    finite = np.concatenate([a[np.isfinite(a)] for a in raw.values()])
    lo, hi = float(finite.min()), float(finite.max())
    return {s: ((a - lo) / (hi - lo)).astype(np.float32) for s, a in raw.items()}, (lo, hi)


def score(cache):
    """Mirror mvi_loco.main(): ONE rng created up front and advanced across the windows in order.
    A fresh rng per window draws different samples -- the same desynchronisation that cost two
    re-runs of the trajectory script (F-050) -- and the parity check would then fail."""
    rng = np.random.default_rng(0)
    out = {}
    for y0, y1 in WINDOWS:
        w = L.build_window(y0, y1, cache, rng=rng)
        if w is None:
            raise SystemExit(f"build_window returned no data for {y0}-{y1}")
        X, y, fold = w
        out[f"{y0}-{y1}"] = {                    # the published baseline, exactly as loco_for_window
            "equal": round(L.cv_auc(X, y, fold, weights=np.ones(6) / 6), 4),
            "supervised": round(L.cv_auc(X, y, fold, supervised=True), 4),
            "n": int(len(y)), "loss_rate": round(float(y.mean()), 4)}
    return out


def main():
    cache = L.load_components()
    print(f"sites with all six components: {sorted(cache)}")

    print("\n(a) published sensitivity (2000-2025)")
    base = score(cache)
    for w, r in base.items():
        print(f"    {w}: equal {r['equal']:.3f}  supervised {r['supervised']:.3f}  n={r['n']}")

    # PARITY: configuration (a) must reproduce the stored published values before (b) is trusted
    ref = json.loads((ROOT / "outputs/sdm/mvi_multiwindow.json").read_text())["cumulative_from_1996"]
    bad = [(w, base[w]["equal"], ref[w]["auc6_equal"], base[w]["supervised"], ref[w]["auc6_supervised_cv"])
           for w in base if abs(base[w]["equal"] - ref[w]["auc6_equal"]) > 0.002
           or abs(base[w]["supervised"] - ref[w]["auc6_supervised_cv"]) > 0.002]
    if bad:
        for b in bad:
            print(f"    PARITY FAIL {b[0]}: equal {b[1]} vs {b[2]}, supervised {b[3]} vs {b[4]}")
        raise SystemExit("configuration (a) does not reproduce mvi_multiwindow.json -- the "
                         "comparison would not be attributable to the sensitivity layer alone")
    print("    PARITY OK: reproduces mvi_multiwindow.json at all four windows")

    print("\n(b) sensitivity rebuilt on 2000-2020 only")
    pre, rng_ = pre2020_normalised(cache)
    for s_, (C6, _) in cache.items():
        a, b = np.isfinite(C6[SENS]), np.isfinite(pre[s_])
        if not np.array_equal(a, b):
            raise SystemExit(f"{s_}: restricted layer has a different finite mask "
                             f"({int(a.sum()):,} vs {int(b.sum()):,} px) -- samples would differ, so "
                             "the comparison would not isolate the sensitivity layer")
    print("    finite masks identical at every site -> both configurations sample the same pixels")
    # Swap the one band IN PLACE rather than copying each site's six-band stack. A copy doubles the
    # footprint (~2 x 4 GB for the Sundarbans and Kachchh grids alone) and risks an OOM. (a) has
    # already been scored, so its data is no longer needed.
    for s_, (C6, _) in cache.items():
        C6[SENS] = pre[s_]
    del pre
    restricted = score(cache)
    for w, r in restricted.items():
        print(f"    {w}: equal {r['equal']:.3f}  supervised {r['supervised']:.3f}")

    print("\nchange from removing the post-outcome years  (negative = the overlap was inflating skill)")
    delta = {}
    for w in base:
        de = restricted[w]["equal"] - base[w]["equal"]
        ds = restricted[w]["supervised"] - base[w]["supervised"]
        delta[w] = {"equal": round(de, 4), "supervised": round(ds, 4)}
        print(f"    {w}: equal {de:+.4f}   supervised {ds:+.4f}")

    out = {"why": "bounds the 2000-2025 vs 1996-2020 temporal overlap in the sensitivity component "
                  "(F-032/F-047); identical folds, sampling and seed in both configurations",
           "published_2000_2025": base, "restricted_2000_2020": restricted,
           "delta_restricted_minus_published": delta,
           "pre2020_global_range": {"lo": rng_[0], "hi": rng_[1]},
           "parity": "configuration (a) reproduced mvi_multiwindow.json to within 0.002"}
    (ROOT / "outputs/sdm/sensitivity_leakage_compare.json").write_text(json.dumps(out, indent=2))
    print("\nsaved -> outputs/sdm/sensitivity_leakage_compare.json")


if __name__ == "__main__":
    main()

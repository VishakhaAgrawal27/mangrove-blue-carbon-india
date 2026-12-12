#!/usr/bin/env python
"""Diagnostic for Table B2 (P41 review): at the Gulf of Kachchh the single best member (GBM) projects LESS habitat loss
with the larger uniform increment (0.895 m: 11.70 %) than with the site's own increment (0.664 m: 13.39 %), while the
ensemble behaves as expected (17.81 % > 13.63 %).

Refits the run's best member exactly (sdm_projection_v2.build: same sample, seed and 2 M evaluation subsample; GBM
random_state=0) and first reproduces both published loss fractions from sdm_projection_v4_kachchh.json, or stops.
Then it locates the pixels whose status differs between the two increments and reads the fitted suitability along
elevation at their distance to water. Read only; writes outputs/sdm/diag_kachchh_b2.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import numpy as np
import sdm_projection_v2 as SP
from sdm_pivot import members

ROOT = SP.ROOT


def q(a, ps=(1, 5, 25, 50, 75, 95, 99)):
    return {f"p{p}": round(float(np.percentile(a, p)), 3) for p in ps} if len(a) else {}


def main():
    pub = json.loads((ROOT / "outputs/sdm/sdm_projection_v4_kachchh.json").read_text())
    assert pub["best_member"] == "GBM", pub["best_member"]
    r_site = pub["modes"]["best_persite"]["projection"]["ssp585_2100"]["rslr"]
    r_uni = pub["modes"]["best_uniform"]["projection"]["ssp585_2100"]["rslr"]
    D = SP.build("kachchh", "2025", 25000, 5, 6)
    gi = np.flatnonzero(D["valid"])
    if len(gi) > 2_000_000:
        gi = gi[D["rng"].choice(len(gi), 2_000_000, replace=False)]
    Eg = D["elev"].ravel()[gi]; Dg = D["dist"].ravel()[gi]; isM = D["ext"].ravel()[gi] == 1
    gbm = members()["GBM"]().fit(D["feats"], D["y"])
    p = lambda s, e=Eg, d=Dg: gbm.predict_proba(np.column_stack([e - s, d]))[:, 1]
    cur = p(0.0) >= 0.5; base = int((cur & isM).sum())
    lost = {r: cur & isM & (p(r) < 0.5) for r in (r_site, r_uni)}
    rep = {}
    for r, mode in ((r_site, "best_persite"), (r_uni, "best_uniform")):
        mine = 100 * int(lost[r].sum()) / base
        ref = pub["modes"][mode]["projection"]["ssp585_2100"]["drowned_pct"]
        rep[mode] = {"rslr": r, "drowned_pct": mine, "published": ref}
        print(f"PARITY {mode}: R={r} drowned {mine:.6f} % vs published {ref:.6f} %", flush=True)
        if abs(mine - ref) > 1e-9:
            raise SystemExit("PARITY FAIL: the refit is not the run's model -- no diagnosis written")
    rescued = lost[r_site] & ~lost[r_uni]          # lost at the smaller rise, suitable again at the larger
    extra = lost[r_uni] & ~lost[r_site]            # lost only at the larger rise
    ftr = D["feats"]; yp = D["y"] == 1
    tr = {"presence_elev": q(ftr[yp, 0]), "absence_elev": q(ftr[~yp, 0]),
          "elev_min": float(ftr[:, 0].min()), "elev_max": float(ftr[:, 0].max()),
          "presence_dist": q(ftr[yp, 1]), "absence_dist": q(ftr[~yp, 1])}
    out = {"doc": __doc__.split("\n\n")[0], "parity": rep, "base_px": base, "training": tr,
           "n_lost_site": int(lost[r_site].sum()), "n_lost_uniform": int(lost[r_uni].sum()),
           "n_rescued": int(rescued.sum()), "n_extra": int(extra.sum())}
    for name, m in (("rescued", rescued), ("extra", extra)):
        e, d = Eg[m], Dg[m]
        out[name] = {"elev": q(e), "elev_minus_uniform": q(e - r_uni), "dist": q(d),
                     "share_below_training_min_at_uniform": float(np.mean(e - r_uni < tr["elev_min"])) if m.any() else None,
                     "share_dist_zero": float(np.mean(d == 0)) if m.any() else None}
    # fitted suitability along elevation at the rescued pixels' distances (median and quartiles)
    grid = np.round(np.arange(-6.0, 10.0001, 0.05), 3)
    curves = {}
    for lab, dv in (("dist_p25", np.percentile(Dg[rescued], 25) if rescued.any() else 0.0),
                    ("dist_p50", np.percentile(Dg[rescued], 50) if rescued.any() else 0.0),
                    ("dist_p75", np.percentile(Dg[rescued], 75) if rescued.any() else 0.0)):
        pv = gbm.predict_proba(np.column_stack([grid, np.full(len(grid), dv)]))[:, 1]
        above = pv >= 0.5
        # intervals where suitability is below 0.5 with suitable elevations both above and below them
        gaps = []; k = 0
        while k < len(grid):
            if not above[k]:
                j = k
                while j + 1 < len(grid) and not above[j + 1]:
                    j += 1
                if k > 0 and j + 1 < len(grid) and above[:k].any() and above[j + 1:].any():
                    gaps.append([float(grid[k]), float(grid[j])])
                k = j + 1
            else:
                k += 1
        curves[lab] = {"dist": float(dv), "suitable_bands_m": _bands(grid, above), "unsuitable_gaps_m": gaps}
    out["suitability_along_elevation"] = curves
    (ROOT / "outputs/sdm/diag_kachchh_b2.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_lost_site", "n_lost_uniform", "n_rescued", "n_extra")}))
    print("rescued:", json.dumps(out["rescued"]))
    print("training:", json.dumps(tr))
    print("curves:", json.dumps(curves))
    print("saved -> outputs/sdm/diag_kachchh_b2.json")


def _bands(grid, above):
    bands = []; k = 0
    while k < len(grid):
        if above[k]:
            j = k
            while j + 1 < len(grid) and above[j + 1]:
                j += 1
            bands.append([float(grid[k]), float(grid[j])]); k = j + 1
        else:
            k += 1
    return bands


if __name__ == "__main__":
    main()

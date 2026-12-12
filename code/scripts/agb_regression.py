"""Task B (review §24 refinement): is the GEDI->field bias AGB-DEPENDENT (a regression beats the scalar)?

Using GEDI agbd (x) and Simard/CMS field-calibrated AGB (y) at our footprints (robust sites n>=100):
  1) ratio y/x by GEDI quintile -> does the multiplicative bias change with AGB (saturation)?
  2) 5-fold CV: compare scalar (y=k*x through origin) vs linear (y=a*x+b) vs isotonic at PREDICTING Simard.
  3) verdict: regression warranted only if it clearly beats the scalar AND ratio varies with AGB.
  4) if warranted, show implied national biomass under regression vs the §24 scalar.
NOTE: Simard is a noisy yr2000 reference; a regression can overfit its noise -> we only adopt it on clear
evidence. Writes outputs/sdm/agb_regression.json.
  python scripts/agb_regression.py
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, rasterio
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]
NROBUST = 100


def _coords(df):
    import json as J
    lon, lat = [], []
    for g in df[".geo"]:
        c = J.loads(g)["coordinates"]; lon.append(c[0]); lat.append(c[1])
    return np.array(lon), np.array(lat)


def pairs(site):
    gf = ROOT / f"data/raw/gedi_{site}.csv"; sf = ROOT / f"data/raw/simard_agb_{site}.tif"
    if not (gf.exists() and sf.exists()):
        return None
    df = pd.read_csv(gf); df = df[np.isfinite(df["agbd"]) & (df["agbd"] > 0)]
    lon, lat = _coords(df)
    with rasterio.open(sf) as d:
        sim = np.array([v[0] for v in d.sample(zip(lon, lat))], float)
    g = df["agbd"].to_numpy(float); m = np.isfinite(sim) & (sim > 0)
    return g[m], sim[m]


def cv_models(x, y, seed=0):
    x2 = x.reshape(-1, 1); kf = KFold(5, shuffle=True, random_state=seed)
    sc, lin, iso = [], [], []
    for tr, te in kf.split(x2):
        k = np.sum(x[tr] * y[tr]) / np.sum(x[tr] ** 2)          # LS scalar through origin
        sc.append(r2_score(y[te], k * x[te]))
        lr = LinearRegression().fit(x2[tr], y[tr]); lin.append(r2_score(y[te], lr.predict(x2[te])))
        ir = IsotonicRegression(out_of_bounds="clip").fit(x[tr], y[tr]); iso.append(r2_score(y[te], ir.predict(x[te])))
    return (round(float(np.mean(sc)), 3), round(float(np.mean(lin)), 3), round(float(np.mean(iso)), 3))


def main():
    robust = {}
    for s in SITES:
        p = pairs(s)
        if p is not None and len(p[0]) >= NROBUST:
            robust[s] = p
    x = np.concatenate([robust[s][0] for s in robust]); y = np.concatenate([robust[s][1] for s in robust])
    print(f"pooled-robust footprints (sites {list(robust)}): n={len(x)}")

    # 1) ratio by GEDI quintile (saturation check)
    q = np.quantile(x, [0, .2, .4, .6, .8, 1.0]); ratio_bins = []
    print("ratio (Simard/GEDI) by GEDI quintile:")
    for i in range(5):
        m = (x >= q[i]) & (x <= q[i + 1])
        if m.sum() > 5:
            rb = float(np.median(y[m] / x[m])); ratio_bins.append({"gedi_range": [round(q[i], 1), round(q[i + 1], 1)], "median_ratio": round(rb, 2), "n": int(m.sum())})
            print(f"  GEDI {q[i]:5.1f}-{q[i+1]:5.1f}: ratio={rb:.2f} (n={int(m.sum())})")

    # 2) CV model comparison
    sc, lin, iso = cv_models(x, y)
    print(f"\n5-fold CV R^2 (predict Simard): scalar={sc}  linear={lin}  isotonic={iso}")

    # full-data linear fit (for reporting the mapping)
    lr = LinearRegression().fit(x.reshape(-1, 1), y)
    a, b = float(lr.coef_[0]), float(lr.intercept_)
    k = float(np.sum(x * y) / np.sum(x ** 2))   # scalar slope
    ratios = [rb["median_ratio"] for rb in ratio_bins]
    ratio_varies = (max(ratios) - min(ratios)) > 0.5 * np.median(ratios) if ratios else False
    better = (lin - sc) >= 0.02 or (iso - sc) >= 0.02
    verdict = ("AGB-DEPENDENT correction warranted (regression beats scalar + ratio varies)"
               if (better and ratio_varies) else
               "SCALAR adequate — regression does NOT clearly beat it / ratio ~constant; keep the §24 scalar")
    out = {"n": int(len(x)), "scalar_slope": round(k, 3), "linear": {"a": round(a, 3), "b": round(b, 2)},
           "cv_r2": {"scalar": sc, "linear": lin, "isotonic": iso}, "ratio_by_quintile": ratio_bins,
           "ratio_varies": bool(ratio_varies), "regression_better": bool(better), "verdict": verdict}
    print(f"\nlinear fit: Simard = {a:.2f}*GEDI + {b:.1f}  | scalar slope k={k:.2f}")
    print("VERDICT:", verdict)
    (ROOT / "outputs/sdm/agb_regression.json").write_text(json.dumps(out, indent=2))
    print("saved -> outputs/sdm/agb_regression.json")


if __name__ == "__main__":
    main()

"""TEST whether the ISRIC soil-salinity layer lifts long-window MVI skill incl. muthupet (review §21).
salinity_stress = salinity_class/3 in [0,1]. Added as a 6th component; compare 5-comp vs 6-comp AUC
(equal + CV-supervised) predicting 1996->2020 GMW loss WITH muthupet. Integrate only if it helps.
  python scripts/salinity_test.py
"""
import sys, json, warnings; from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mvi_longwindow_validate import site_pixels, cv_auc, COMPS, ROOT
SITES=["sundarbans","kachchh","coringa","bhitarkanika","krishna","muthupet"]
def sal_on_grid(site, prof):
    f=ROOT/f"data/raw/salinity_{site}.tif"
    if not f.exists(): return None
    dst=np.full((prof["height"],prof["width"]),np.nan,np.float32)
    with rasterio.open(f) as s:
        reproject(rasterio.band(s,1),dst,dst_transform=prof["transform"],dst_crs=prof["crs"],
                  src_transform=s.transform,src_crs=s.crs,resampling=Resampling.nearest)
    return np.clip(np.nan_to_num(dst,nan=0.0)/3.0,0,1).astype(np.float32)
def site_pixels_sal(site,rng):
    out=site_pixels(site,rng=rng)
    if out is None: return None
    X,y,r,c=out
    prof=rasterio.open(ROOT/f"outputs/vulnerability/mvi_{COMPS[0]}_{site}.tif").profile
    s=sal_on_grid(site,prof)
    if s is None: return None
    return np.column_stack([X, s.ravel()[r*prof["width"]+c]]), y, r, c
def run(with_sal):
    rng=np.random.default_rng(0); Xs,ys,blk=[],[],[]
    for i,s in enumerate(SITES):
        out=site_pixels_sal(s,rng) if with_sal else site_pixels(s,rng=rng)
        if out is None: continue
        X,y,r,c=out; Xs.append(X); ys.append(y)
        blk.append((r*3//(r.max()+1))*3+(c*3//(c.max()+1))+100*i)
    X=np.vstack(Xs); y=np.concatenate(ys); fold=np.concatenate(blk)%5
    sup=make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,class_weight="balanced")).fit(X,y)
    names=COMPS+(["salinity"] if with_sal else [])
    return dict(n=int(len(y)),auc_equal=round(cv_auc(X,y,fold,weights=np.ones(X.shape[1])/X.shape[1]),3),
                auc_supervised_cv=round(cv_auc(X,y,fold,supervised=True),3),
                stdcoef=dict(zip(names,sup.named_steps["logisticregression"].coef_[0].round(3).tolist())))
def main():
    print("ALL 6 SITES incl muthupet; 1996->2020 GMW loss; spatial-block CV")
    r5=run(False); print(" 5 components     :",r5)
    r6=run(True);  print(" 6 (+ISRIC salin.):",r6)
    v=("HELPS — integrate ISRIC salinity" if (r6["auc_supervised_cv"]-r5["auc_supervised_cv"]>=0.03 or r6["auc_equal"]-r5["auc_equal"]>=0.03) else "does NOT meaningfully help (coarse 250m class map; needs finer/field salinity)")
    print(" VERDICT:",v)
    (ROOT/"outputs/sdm/salinity_test.json").write_text(json.dumps({"five":r5,"six_with_salinity":r6,"verdict":v},indent=2))
    print("saved -> outputs/sdm/salinity_test.json")
main()
